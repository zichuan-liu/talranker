
import logging
import requests
import random
import backoff
import os
from openai import OpenAI
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed

logger = logging.getLogger(__name__)


openAIProxyURL = ""
all_keys = []

#pip install perplexityai
ppl_key="pplx-xxxxxxxxxxxxxxxxxxxx"
try:
    from perplexity import Perplexity
except Exception:
    Perplexity=None

class LLMInterface:
    def __init__(self, model_name,generation_config: dict = None,openai_api_key=None, vllm_model=None, stop=None):
        if model_name == None:
            raise Exception("no model name is provided to init the llm interface")
        elif "Qwen" in model_name:
            if vllm_model:
                self.model=vllm_model
            else:
                from vllm import LLM, SamplingParams
                from vllm.distributed.parallel_state import destroy_model_parallel
                from vllm.inputs.data import TokensPrompt
                import torch
                os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
                number_of_gpu = torch.cuda.device_count()
                self.model = LLM(model=model_name, tensor_parallel_size=number_of_gpu, max_model_len=24000, enable_prefix_caching=True, gpu_memory_utilization=0.9)

        self.model_name = model_name
        self.generation_config = generation_config
        self.stop = stop

        if openai_api_key==None:
            self.openai_api_key = random.choice(all_keys)
        else:
            self.openai_api_key = openai_api_key
        self.ppl_api_key = ppl_key

    def _backoff_handler(details):
        logger.warning("Backing off {wait:0.1f} seconds after {tries} tries "
                       "calling function {target} with args kwargs "
                       "{kwargs}".format(**details))

        # Log the exception with full traceback
        logger.error(f"Exception details: {details.get('exception')}")

    def _giveup_handler(details):
        return None

    @backoff.on_exception(backoff.expo, requests.exceptions.RequestException, on_backoff=_backoff_handler, max_tries=5,
                          on_giveup=_giveup_handler)
    def generate(self, prompt):
        llm_result = None
        if 'gemini' in self.model_name:
            llm_result = ""
        elif 'gpt' in self.model_name:
            client = OpenAI(
                            api_key=self.openai_api_key,
                            base_url=openAIProxyURL
                        )
            try:
                if isinstance(prompt, list):
                    messages = prompt
                else:
                    messages = [{"role": "user", "content": prompt}]

                chat_completion_kwargs = {
                    "messages": messages,
                    "model": self.model_name
                }
                response = client.chat.completions.create(**chat_completion_kwargs)

                llm_result = response.choices[0].message.content
            except Exception as e:
                logger.error(f"error when call OPENAI : {e}")            
        elif "Qwen" in self.model_name:
            if isinstance(prompt, list):
                messages = prompt
            else:
                messages = [{"role": "user", "content": prompt}]
            outputs = self.model.generate(messages, use_tqdm=False)
            llm_result=outputs[0].outputs[0].text
        else:
            llm_result = ""
        logger.debug(llm_result)  # TODO store in s3

        return llm_result
        
    @backoff.on_exception(backoff.expo, requests.exceptions.RequestException, on_backoff=_backoff_handler, max_tries=5,
                          on_giveup=_giveup_handler)
    def search(self, prompt):
        llm_result = None
        if 'gpt' in self.model_name:
            client = OpenAI(
                            api_key=self.openai_api_key,
                            base_url=openAIProxyURL
                        )
            try:
                response = client.chat.completions.create(
                    messages=[
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                    model=self.model_name,
                )
                llm_result = response#.choices[0].message.content
            except Exception as e:
                logger.error(f"error when call OPENAI : {e}")
        elif "perplexity" in self.model_name:
            client = Perplexity(api_key=self.ppl_api_key)
            try:
                response = client.responses.create(
                    preset="pro-search",
                    input=prompt,
                    tools=[
                        {
                            "type": "web_search",
                            "user_location": {
                                "country": "US",
                                "city": "Cupertino",
                                "latitude": 37.322998,
                                "longitude": -122.032182
                            }
                        }
                    ]
                )
                llm_result = response#.output_text
            except Exception as e:
                logger.error(f"error when call Perplexity: {e}")
            
        logger.debug(llm_result)
        return llm_result

    def encode_image(self, image_path: str) -> str:
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')
        except FileNotFoundError:
            return None
        except Exception as e:
            return None

class ParallelLLMProcessor:
    def __init__(self, model_name, api_keys=all_keys, max_workers=10, stop=None,max_tries=5):
        self.model_name = model_name
        self.api_keys = api_keys
        self.max_workers = max_workers
        self.max_tries=max_tries
        self.interfaces = [LLMInterface(model_name, openai_api_key=key, stop=stop) for key in api_keys]

    def _single_query(self, index, prompt):
        for attempt in range(self.max_tries):
            interface = self.interfaces[(index + attempt) % len(self.interfaces)]
            try:
                response = interface.generate(prompt)
                if response is not None:
                    return index, response
                else:
                    logger.warning(f"Query attempt {attempt + 1} failed for index {index}: Result is None")
            except Exception as e:
                logger.error(f"Error in batch query at index {index} attempt {attempt + 1}: {e}")
        return index, None

    def generate(self, prompts):
        results = [None] * len(prompts)
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_index = {
                executor.submit(self._single_query, i, prompt): i 
                for i, prompt in enumerate(prompts)
            }
            
            for future in as_completed(future_to_index):
                idx, response = future.result()
                results[idx] = response
        return results

if __name__ == "__main__":
    llm = LLMInterface('gpt-4o-2024-11-20')
    llm_result = llm.generate("what is this website?")
    print(llm_result)