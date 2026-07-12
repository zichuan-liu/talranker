import logging
import math
import os
import time
from typing import List, Tuple

import torch
from mteb.models.rerankers_custom import RerankerWrapper
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


logger = logging.getLogger(__name__)


class DirectPointwiseReranker(RerankerWrapper):
    name: str = "direct-pointwise"

    def __init__(
        self,
        model_name_or_path: str = "Lux1997/Direct-Point-4B",
        batch_size: int = 999999999999,
        context_size: int = 16000,
        max_output_tokens: int = 2048,
        fp_options: str = "float16",
        num_gpus: int = 1,
        mode: str = "non_cot",
        dataset_prompt: str = None,
        **kwargs,
    ):
        super().__init__(model_name_or_path, batch_size=batch_size, fp_options=fp_options, **kwargs)
        self.context_size = context_size
        self.max_output_tokens = max_output_tokens
        self.num_gpus = int(num_gpus)
        self.mode = mode.lower()
        self.dataset_prompt = dataset_prompt
        
        # Performance tracking
        self.total_inference_time = 0.0
        self.total_samples_processed = 0

        if self.mode not in {"cot", "non_cot"}:
            raise ValueError(f"mode must be 'cot' or 'non_cot', got: {mode}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.true_token = self.tokenizer(" true", add_special_tokens=False).input_ids[0]
        self.false_token = self.tokenizer(" false", add_special_tokens=False).input_ids[0]

        self.model = LLM(
            model=model_name_or_path,
            tensor_parallel_size=self.num_gpus,
            trust_remote_code=True,
            max_model_len=context_size,
            gpu_memory_utilization=0.9,
            dtype=fp_options,
        )

        if self.mode == "cot":
            self.sampling_params = SamplingParams(
                temperature=0.0,
                max_tokens=max_output_tokens,
                logprobs=20,
                stop=["</think> true", "</think> false"],
                skip_special_tokens=False,
            )
        else:
            self.sampling_params = SamplingParams(
                temperature=0.0,
                max_tokens=1,
                logprobs=20,
                allowed_token_ids=[self.true_token, self.false_token],
                skip_special_tokens=False,
            )

    def _build_prompt(self, query: str, doc_content: str) -> str:
        if self.dataset_prompt:
            query = self.dataset_prompt.replace("FILL_QUERY_HERE", query)

        # Pre-truncate massively long texts to save tokenizer time
        if len(doc_content) > 150000:
            doc_content = doc_content[:150000]

        # Calculate max tokens allowed for the document
        # Leave room for output tokens, query, system prompt, and a safety margin
        query_len = len(self.tokenizer.encode(query, add_special_tokens=False))
        max_doc_tokens = self.context_size - self.max_output_tokens - query_len - 100
        if max_doc_tokens < 100:
            max_doc_tokens = 100

        # Fast heuristic: only tokenize if string length > max_tokens * 2
        if len(doc_content) > max_doc_tokens * 2:
            doc_tokens = self.tokenizer.encode(doc_content, add_special_tokens=False)
            if len(doc_tokens) > max_doc_tokens:
                doc_content = self.tokenizer.decode(doc_tokens[:max_doc_tokens], skip_special_tokens=True)

        if self.mode == "cot":
            return (
                "Determine if the following passage is relevant to the query. "
                "Answer only with 'true' or 'false'.\n"
                f"Query: {query}\n"
                f"Passage: {doc_content}\n"
                "<think>"
            )
        return (
            "Determine if the following passage is relevant to the query. "
            "Answer only with 'true' or 'false'.\n"
            f"Query: {query}\n"
            f"Passage: {doc_content}\n"
            "Answer:"
        )

    def _fix_incomplete_cot(
        self, original_prompts: List[str], generated_texts: List[str]
    ) -> Tuple[List[str], List[int], List[float]]:
        cleaned_texts = []
        for text in generated_texts:
            text = text.rstrip()
            if not text.endswith((".", "!", "?")):
                last_punct = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
                if last_punct != -1:
                    text = text[: last_punct + 1]
            cleaned_texts.append(text.strip())

        forced_prompts = [
            f"{original_prompt}\n{cleaned_text}\n</think>"
            for original_prompt, cleaned_text in zip(original_prompts, cleaned_texts)
        ]
        forced_params = SamplingParams(
            temperature=0.0,
            max_tokens=1,
            logprobs=20,
            allowed_token_ids=[self.true_token, self.false_token],
            skip_special_tokens=False,
        )
        outputs = self.model.generate(forced_prompts, forced_params)

        all_texts, all_counts, all_scores = [], [], []
        for output in outputs:
            text = output.outputs[0].text
            token_count = len(output.outputs[0].token_ids)
            final_logits = output.outputs[0].logprobs[-1] if output.outputs[0].logprobs else {}
            score = self._score_from_final_logits(final_logits)
            all_texts.append(text)
            all_counts.append(token_count)
            all_scores.append(score)
        return all_texts, all_counts, all_scores

    def _score_from_final_logits(self, final_logits) -> float:
        fallback_lp = -5.0
        true_lp = final_logits[self.true_token].logprob if self.true_token in final_logits else fallback_lp
        false_lp = final_logits[self.false_token].logprob if self.false_token in final_logits else fallback_lp
        true_score = math.exp(true_lp)
        false_score = math.exp(false_lp)
        denom = true_score + false_score
        if denom == 0:
            return 0.5
        return true_score / denom

    def _process_with_vllm(self, prompts: List[str]):
        outputs = self.model.generate(prompts, self.sampling_params)
        all_outputs = []
        all_token_counts = []
        all_scores = []

        incomplete_prompts = []
        incomplete_texts = []
        incomplete_indices = []

        for i, output in enumerate(outputs):
            text = output.outputs[0].text
            token_count = len(output.outputs[0].token_ids)
            final_logits = output.outputs[0].logprobs[-1] if output.outputs[0].logprobs else {}
            has_tf = self.true_token in final_logits and self.false_token in final_logits

            if self.mode == "cot" and not has_tf:
                all_outputs.append(None)
                all_token_counts.append(None)
                all_scores.append(None)
                incomplete_prompts.append(prompts[i])
                incomplete_texts.append(text)
                incomplete_indices.append(i)
                continue

            score = self._score_from_final_logits(final_logits)
            all_outputs.append(text)
            all_token_counts.append(token_count)
            all_scores.append(score)

        if self.mode == "cot" and incomplete_indices:
            fixed_texts, fixed_counts, fixed_scores = self._fix_incomplete_cot(incomplete_prompts, incomplete_texts)
            for idx, text, count, score in zip(incomplete_indices, fixed_texts, fixed_counts, fixed_scores):
                all_outputs[idx] = text
                all_token_counts[idx] = count
                all_scores[idx] = score

        return all_outputs, all_token_counts, all_scores

    @torch.inference_mode()
    def predict(self, input_to_rerank, **kwargs):
        inputs = list(zip(*input_to_rerank))
        if len(input_to_rerank[0]) == 2:
            queries, passages = inputs
            instructions = None
        else:
            queries, passages, instructions = inputs

        if instructions is not None and instructions[0] is not None:
            queries = [
                f"{q} {ins}".strip() if q.strip() != ins.strip() else q.strip()
                for ins, q in zip(instructions, queries)
            ]

        if isinstance(passages[0], dict):
            passages = [f"{v['title']} {v['text']}" if "title" in v else v["text"] for v in passages]

        prompts = [self._build_prompt(query, passage) for query, passage in zip(queries, passages)]
        logger.info("Example prompt:\n%s", prompts[0] if prompts else "")

        start_time = time.time()
        _, _, scores = self._process_with_vllm(prompts)
        duration = time.time() - start_time
        
        avg_time = duration / len(prompts) if prompts else 0
        self.total_inference_time += duration
        self.total_samples_processed += len(prompts)
        logger.info(f"Batch inference completed. Total time: {duration:.2f}s, Avg time per sample: {avg_time:.4f}s")
        
        return scores


def set_runtime_env():
    os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
