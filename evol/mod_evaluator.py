from abc import ABC, abstractmethod
from typing import List, Union, Any

class BaseEvaluator(ABC):
    @abstractmethod
    def initial_evaluate(self, metadata, instruction) ->  List[bool]:
        pass
    #def evaluate(self, instructions: List[str], responses: List[str], eval_type: str = None) -> List[float]:
    #    pass

import asyncio
from typing import List, Tuple
import re
import numpy
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from rouge_score import rouge_scorer
import nltk
from nltk.translate.bleu_score import sentence_bleu
from sentence_transformers import SentenceTransformer
import torch
from mod_generator import BaseGenerator
from mod_prompts import ANALYZER_INSTRUCTION_PROMPT, ANALYZER_SYSTEM_PROMPT


class FailureDetectorEvaluator(BaseEvaluator):
    """
    A specialized evaluator class that detects potential "failure" responses 
    based on predefined regular-expression patterns. It also checks for invalid 
    formatting, calculates ROUGE/BLEU-based similarity scores, and can remove 
    instructions from a batch if they fail certain criteria.
    """

    def __init__(self, generator: BaseGenerator, max_workers: int = 4):
        """
        Initialize the FailureDetectorEvaluator with:
          - a text generator (though not heavily used here),
          - a maximum number of worker threads for parallel processing.

        This constructor also compiles several regex patterns used 
        to detect "failure" responses and sets up a ROUGE scorer 
        and an embedding model if needed.
        """
        self.generator = generator

        # Patterns used to detect various "failure" signals in text
        self.stagnant_pattern = re.compile(
            r"\b(understood|thank you|noted|got it|okay|alright)\b.*\?$",
            re.IGNORECASE
        )
        self.insufficient_pattern = re.compile(
            r"\b(sure|certainly|of course|happy to help)\b.*\?$|what do you mean|could you explain",
            re.IGNORECASE
        )
        self.loss_pattern = re.compile(
            r"please provide|need more information|could you clarify|what exactly",
            re.IGNORECASE
        )
        self.blacklist_pattern = re.compile(
            r"image|images|graphgraphs|picture|pictures|file|files|draw|video|audio|music|flowchart|diagram",
            re.IGNORECASE
        )

        # A thread pool executor allows us to run blocking tasks in parallel
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.num_workers = max_workers
        
        # ROUGE scorer for text similarity
        self.rouge_scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
        # SentenceTransformer for embedding-based analyses (not shown in detail here)
        self.embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    
    def rouge_tokenize(self, text):
        """
        Tokenize a text string for the ROUGE scorer. If text is not 
        a string, it prints the content for debugging and converts it to string.
        """
        if not isinstance(text, str):
            print(text)
        return self.rouge_scorer._tokenizer.tokenize(str(text).lower())
    
    def bleu_tokenize(self, text):
        """
        Tokenize a text (or a list of text tokens) using NLTK's word_tokenize. 
        Prints the text for debugging.
        """
        if isinstance(text, list):
            text = ' '.join(text)
        print(text)
        return nltk.word_tokenize(str(text).lower())

    def structural_analysis(self, text):
        """
        Simple function that does a basic structural analysis of 'text', counting 
        how many times words like "if", "else if", "else", and "output" appear.
        
        Returns a dictionary with these counts.
        """
        lower_text = str(text).lower()
        num_if       = lower_text.count("if")
        num_else_if  = lower_text.count("else if")
        num_else     = lower_text.count("else")
        num_outputs  = lower_text.count("output")
        return {
            "num_if": num_if,
            "num_else_if": num_else_if,
            "num_else": num_else,
            "num_outputs": num_outputs
        }
    
    def generate_ngrams(self, tokens, n=2):
        """
        Return a list of n-grams (tuples) from a sequence of tokens.
        For example, n=2 yields bigrams.
        """
        return list(zip(*[tokens[i:] for i in range(n)]))

    def calc_jaccard_score(self, text_a, text_b, n=2):
        """
        Calculate Jaccard similarity between two texts based on n-grams.
        Jaccard = intersection / union. Tokenize both texts, then generate 
        n-grams and compute intersection over union.
        """
        tokens_a = self.bleu_tokenize(text_a)
        tokens_b = self.bleu_tokenize(text_b)
        ngrams_a = set(self.generate_ngrams(tokens_a, n))
        ngrams_b = set(self.generate_ngrams(tokens_b, n))
        intersection = ngrams_a.intersection(ngrams_b)
        union = ngrams_a.union(ngrams_b)
        return len(intersection) / len(union) if union else 0.0

    def calc_bleu_score(self, reference_text, candidate_text):
        """
        Use NLTK's sentence_bleu to calculate a BLEU score comparing 
        candidate_text to a reference_text.
        """
        return sentence_bleu(
            [self.bleu_tokenize(reference_text)], 
            self.bleu_tokenize(candidate_text)
        )
    
    def calc_rouge_score(self, reference_text, candidate_text):
        """
        Use the stored ROUGE scorer to compute the fmeasure for 'rougeL' 
        between reference_text and candidate_text.
        """
        return self.rouge_scorer.score(
            str(reference_text), 
            str(candidate_text)
        )["rougeL"].fmeasure
    
    def is_failure(self, response: str) -> bool:
        """
        Return True if the response matches any of the 'failure' patterns:
        - 'stagnant_pattern'
        - 'insufficient_pattern'
        - 'loss_pattern'
        - 'blacklist_pattern'
        """
        return (
            bool(self.stagnant_pattern.search(response)) or
            bool(self.insufficient_pattern.search(response)) or
            bool(self.loss_pattern.search(response)) or
            bool(self.blacklist_pattern.search(response))
        )
    
    def is_invalid(self, response: str) -> bool:
        """
        Return True if the response is invalid based on certain heuristics:
        - If the response ends with "that: "
        - If the response ends with ! or ? or doesn't end with a period
        """
        requirement = response.strip()
        if re.search(r"that:\s*$", requirement, re.IGNORECASE):
            return True
        if (requirement.endswith('!') or requirement.endswith('?') or not requirement.endswith('.')):
            return True

    async def initial_evaluate(self, batch_metadata, batch_instructions):
        """
        Asynchronous evaluation of a batch of instructions to filter out 
        failures or invalid instructions, removing them from further processing.
        
        :param batch_metadata: Metadata corresponding to each instruction.
        :param batch_instructions: The actual instructions to be filtered.
        
        :return: A tuple (batch_instructions, batch_metadata) with 
                 any invalid items removed.
        """
        # Recreate or reactivate the executor if necessary
        if self.executor is None or self.executor._shutdown:
            self.executor = ThreadPoolExecutor(max_workers=self.num_workers)

        loop = asyncio.get_running_loop()
        
        # 1) Check for "failure" instructions in parallel threads
        failure_futures = [
            loop.run_in_executor(self.executor, self.is_failure, response) 
            for response in batch_instructions
        ]
        # Gather the results
        evaluation_results = await asyncio.gather(*failure_futures)

        # Remove items marked as failure
        for idx, (generated_instruction, is_not_valid) in enumerate(zip(batch_instructions, evaluation_results)):
            if is_not_valid:
                batch_instructions.pop(idx)
                batch_metadata.pop(idx)
        
        # 2) Check for "invalid" instructions in parallel threads
        invalid_futures = [
            loop.run_in_executor(self.executor, self.is_invalid, response) 
            for response in batch_instructions
        ]
        # Gather the results
        evaluation_results = await asyncio.gather(*invalid_futures)

        # Remove items marked as invalid
        for idx, (generated_instruction, is_not_valid) in enumerate(zip(batch_instructions, evaluation_results)):
            if is_not_valid:
                batch_instructions.pop(idx)
                batch_metadata.pop(idx)
        
        # Return the filtered instructions and metadata
        return batch_instructions, batch_metadata
    
    async def post_process(self, batch_metadata, batch_instruction, all_instructions):
        """
        Post-processing step run after instructions have been initially 
        evaluated. Computes average ROUGE scores among the new instructions 
        vs. all existing instructions, storing the result in 'batch_metadata'.
        
        :param batch_metadata: Metadata for the final set of instructions.
        :param batch_instruction: The final list of instructions after filtering.
        :param all_instructions: All instructions to compare against for scoring.
        
        :return: Updated (batch_metadata, batch_instruction) with similarity measures added.
        """
        loop = asyncio.get_event_loop()  
        for idx, (metadata, instruction) in enumerate(zip(batch_metadata, batch_instruction)):
            measures = {}
            if not isinstance(instruction, str):
                    print('in instruction')
                    print(instruction)
                    print(type(instruction))
            for cur_inst in all_instructions:
                if not isinstance(cur_inst, str):

                    print('in all instructions')
                    print(cur_inst)
                    print(type(cur_inst))
            # Use loop.run_in_executor to handle async map calls
            rouge_futures = [loop.run_in_executor(
                self.executor,
                partial(self.calc_rouge_score, str(existing_instruction), str(instruction))
                ) 
                for existing_instruction in all_instructions]
            rouge_scores = await asyncio.gather(*rouge_futures)
            
            #bleu_futures = [loop.run_in_executor(executor, self.calc_bleu_score(str(existing_instruction), str(instruction))) for existing_instruction in all_instructions]
            #bleu_scores = await asyncio.gather(*bleu_futures)

            #jaccard_futures = [loop.run_in_executor(executor, self.calc_jaccard_score(str(existing_instruction), str(instruction))) for existing_instruction in all_instructions]
            #jaccard_scores = await asyncio.gather(*jaccard_futures)

            measures = {'rouge': numpy.mean(rouge_scores),}
            #            'bleu': numpy.mean(bleu_scores),
            #            'jaccard': numpy.mean(jaccard_scores)}
            batch_metadata[idx]['measures'] = measures
        return batch_metadata, batch_instruction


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
    
    async def get_rouge_eval(self, instruction_data, responses: List[str]):
        processed_instruction_data = []
        processed_instruction_metadata = []

        loop = asyncio.get_event_loop()   
        with self.executor as executor:
            for instruction_to_be_processed in responses:
                 # Check and ensure instruction_to_be_processed is a string
                #if isinstance(instruction_to_be_processed, list):
                    # If it is a list, join into a single string (if that makes sense for your case)
                #    instruction_to_be_processed = " ".join(instruction_to_be_processed)
                
                new_instruction_tokens = self.rouge_tokenize(str(instruction_to_be_processed))
                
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