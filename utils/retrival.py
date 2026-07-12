
import json
from tqdm import tqdm
import os,sys
import logging
import re
import time
try:
  from ddgs import DDGS#pip install ddgs
except ImportError:
  DDGS=None
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)
from utils.llm_interface import LLMInterface


def extract_answer(response):
    """Extract the answer text from Perplexity API response.

    Answer is in the output item with type='message' at content[0].text.
    """
    for item in response.get('output', []):
        if item.get('type') == 'message':
            content = item.get('content', [])
            if content:
                return content[0].get('text', '')
    return ''
def extract_search_data(response):
    """Extract search results and queries from Perplexity API response.

    Returns (references, urls, tool_references, queries) matching search_agent schema.
    """
    references = []
    tool_references = {}
    queries = []

    round_num = 0
    for item in response.get('output', []):
        if item.get('type') != 'search_results':
            continue

        round_num += 1
        item_queries = item.get('queries', [])
        queries.extend(item_queries)

        tr_results = []
        for res in item.get('results', []):
            idx = res.get('id', len(references) + 1)
            body = res.get('snippet', '')
            title = res.get('title', '')
            url = res.get('url', '')

            tr_results.append({
                "Body": body,
                "Index": str(idx - 1),  # 0-based for grader
                "Title": title,
                "Url": url,
            })
            references.append({
                "body": body,
                "title": title,
                "url": url,
            })

        tool_references[f"knowledge_search_{round_num}"] = {
            "ToolName": "knowledge_search",
            "ToolRequest": json.dumps({
                "is_user_intent_query": True,
                "query": ", ".join(item_queries) if item_queries else "",
            }),
            "Results": tr_results,
        }

    urls = [ref["url"] for ref in references]
    return references, urls, tool_references, queries
def convert_citations(answer):
    """Convert 1-based citations to 0-based for the grader.

    Handles two formats from Perplexity:
        - [web:N] (pro-search/deep-research) → [N-1]
        - [N]     (fast-search)              → [N-1]

    The grader regex expects bare 0-based integers: [0], [1], [1, 2], etc.
    """
    if re.search(r"\[web:\d+\]", answer):
        return re.sub(r"\[web:(\d+)\]", lambda m: f"[{int(m.group(1)) - 1}]", answer)

    def shift(m):
        val = int(m.group(1))
        return f"[{val - 1}]" if val >= 1 else m.group(0)
    return re.sub(r"\[(\d+)\]", shift, answer)

def perplexity_scraping(input_query, n=5, max_tries = 5, return_ans=True, with_url=False):
  for attempt in range(max_tries):
    llm=LLMInterface("perplexity")
    response = llm.search(input_query)
    resp_dict = response.model_dump()
    raw_answer = extract_answer(resp_dict)
    references, urls, tool_references, queries = extract_search_data(resp_dict)
    answer = convert_citations(raw_answer)#+'\n'+'\n'.join([f'[{i}] {url}' for i, url in enumerate(urls)])
    if with_url:
      answer+='\n'+'\n'.join([f'[{i}] {url}' for i, url in enumerate(urls)])

    key_map = {"body": "passage"}
    information = [{key_map.get(k, k): v for k, v in d.items()} for d in references]
    information = [
        {**item, "query": input_query}
        for item in information
    ]
    if information:
      if return_ans:
        return [answer]
      return information[:n]
    logging.warning(f"Attempt {attempt+1}/{max_tries} failed for perplexity_scraping with query: {input_query}")
    time.sleep(0.5)
  logging.error(f"perplexity_scraping failed after {max_tries} for query: {input_query}")
  return []
  
#====================================================================================

def ddg_scraping(input_query, n=5, max_tries=5, return_ans=False):#pip install ddgs
  for attempt in range(max_tries):
      try:
          with DDGS() as ddgs:
              results = list(ddgs.text(
                  input_query,
                  max_results=n,
                  safesearch="off"
              ))
          formatted_results = [
              {
                  **{k: v for k, v in item.items() if k not in ["href", "body"]},
                  "url": item["href"],
                  "passage": item["body"],
                  "query": input_query
              }
              for item in results
          ]
          if formatted_results:
              return formatted_results[:n]
          logging.warning(f"Attempt {attempt+1}/{max_tries} returned empty results for query: {input_query}")
      except Exception as e:
          logging.error(f"Attempt {attempt+1}/{max_tries} failed with error: {str(e)} for query: {input_query}")
      time.sleep(0.5)
  logging.error(f"ddg_scraping failed after {max_tries} attempts for query: {input_query}")
  return []


if __name__ == "__main__":
  input_query = "what is trump"
  passage_list = perplexity_scraping(input_query, 5)
  print(passage_list)
