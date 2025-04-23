from abc import ABC, abstractmethod
from typing import List, Union, Any

class BaseEvaluator(ABC):
    @abstractmethod
    def initial_evaluate(self, responses: List[str]) ->  List[bool]:
        pass
    def evaluate(self, instructions: List[str], responses: List[str], eval_type: str = None) -> List[float]:
        pass

import asyncio
from typing import List, Tuple
import re
import numpy
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from rouge_score import rouge_scorer
from mod_generator import BaseGenerator
from mod_database import DataBase
from mod_prompts import ANALYZER_INSTRUCTION_PROMPT, ANALYZER_SYSTEM_PROMPT


class FailureDetectorEvaluator(BaseEvaluator):
    def __init__(self, generator: BaseGenerator, max_workers: int = 4):
        self.generator = generator
        self.stagnant_pattern = re.compile(r"\b(understood|thank you|noted|got it|okay|alright)\b.*\?$", re.IGNORECASE)
        self.insufficient_pattern = re.compile(r"\b(sure|certainly|of course|happy to help)\b.*\?$|what do you mean|could you explain", re.IGNORECASE)
        self.loss_pattern = re.compile(r"please provide|need more information|could you clarify|what exactly", re.IGNORECASE)
        self.blacklist_pattern = re.compile(r"image|images|graphgraphs|picture|pictures|file|files|draw|video|audio|music|flowchart|diagram", re.IGNORECASE)
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.num_workers = max_workers
        self.scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)

    def is_failure(self, response: str) -> bool:
        return (
            bool(self.stagnant_pattern.search(response)) or
            bool(self.insufficient_pattern.search(response)) or
            bool(self.loss_pattern.search(response)) or
            bool(self.blacklist_pattern.search(response))
        )
    
    def detect_failures(self, response: str) -> float:
        failure_future = self.executor.submit(self.is_failure, response)
        failures = failure_future.result()
        return float(failures)
    
#'''def change_approved(self, before, after):
        #if before == after:
        #    return False, "same"
#        if after.count('\n') > after.count(" ") * 2:
#            return False, "too many lines"
#        if after.count('\n') == after.count("- ") > 10:
#            return False, "too many items"
#        if self.prompt_templates['base'] and self.prompt_templates['base'] in after:
#            return False, "prompt leaked 1"
#        if "#New Prompt#" in after:
#            return False, "prompt leaked 2"
#        if "new prompt" in after.lower():
#            return False, "prompt leaked 3"'''

    async def initial_evaluate(self, responses: List[str]) ->  List[bool]:
        if self.executor is None or self.executor._shutdown:
            self.executor = ThreadPoolExecutor(max_workers= self.num_workers)

        loop = asyncio.get_running_loop()
        # Submit each task to the executor and use `run_in_executor` to await them
        failure_futures = [loop.run_in_executor(self.executor, self.is_failure, response) for response in responses]
        # Await all the results
        return await asyncio.gather(*failure_futures)
    
    async def get_llm_eval(self, instruction: str, response: str) -> Union[float, Exception]:
        analyser_instruction_prompt = ANALYZER_INSTRUCTION_PROMPT
        try:
            result = await self.generator.agenerate(
                prompt_or_messages=analyser_instruction_prompt.format(instruction=instruction, response=response),
                system_prompt=ANALYZER_SYSTEM_PROMPT,
                #temperature=0.0
            )
            return result
        except Exception as e:
            print(f"Error in LLM evaluation: {e}")
            return "VOIDVOID"
    
    async def get_rouge_eval(self, instruction_data: DataBase, responses: List[str]):
        processed_instruction_data = []
        processed_instruction_metadata = []

        loop = asyncio.get_event_loop()   
        with self.executor as executor:
            for instruction_to_be_processed in responses:
                 # Check and ensure instruction_to_be_processed is a string
                #if isinstance(instruction_to_be_processed, list):
                    # If it is a list, join into a single string (if that makes sense for your case)
                #    instruction_to_be_processed = " ".join(instruction_to_be_processed)
                
                new_instruction_tokens = self.scorer._tokenizer.tokenize(str(instruction_to_be_processed))
                
                # Use loop.run_in_executor to handle async map calls
                rouge_futures = [loop.run_in_executor(executor, partial(rouge_scorer._score_lcs, new_instruction_tokens), tokens) 
                                for tokens in instruction_data.all_instruction_tokens]
                
                # Gather the results and compute fmeasures
                rouge_scores = await asyncio.gather(*rouge_futures)
                fmeasures = [score.fmeasure for score in rouge_scores if hasattr(score, 'fmeasure')]
                
                if not fmeasures or max(fmeasures) <= 0.8:
                    processed_instruction_data.append(instruction_to_be_processed)
                    processed_instruction_metadata.append(float(numpy.mean(fmeasures)))
                    #print(processed_instruction_metadata)
            #print("length of list of instructions kept after self-instruct: " + str(len(processed_instruction_data)))
        return processed_instruction_metadata, processed_instruction_data


    async def evaluate(self, instruction_data, responses: List[str], eval_type: str = None):# -> Union[Tuple[List[Any], List[Any]], List[float]]:
        if self.executor is None or self.executor._shutdown:
            self.executor = ThreadPoolExecutor(max_workers= self.num_workers)

        if eval_type == "llm":
            scores = await asyncio.gather(
                *[self.get_llm_eval(instruction, response) for instruction, response in zip(instruction_data, responses)]
            )
            return scores
        
        elif eval_type == "rouge":
            metadata, scores = await self.get_rouge_eval(instruction_data, responses)
            return metadata, scores
        
        else:
            raise ValueError("evaluation type not mentioned")