# This file defines a base evaluator interface and a specialized evaluator 
# for detecting potential failures in generated responses. Also includes 
# methods for evaluating text with ROUGE, BLEU, or via a language model.

from abc import ABC, abstractmethod
from typing import List, Union, Any

class BaseEvaluator(ABC):
    """
    Base interface for evaluators. 
    All evaluators must implement 'initial_evaluate'.
    """
    @abstractmethod
    def initial_evaluate(self, metadata, instruction) -> List[bool]:
        """
        Abstract method for initial evaluation of instructions.
        Subclasses should implement their specialized logic.
        """
        pass
    # The following method signature is commented out but might be used 
    # later for further evaluation logic:
    # 
    # def evaluate(self, instructions: List[str], responses: List[str], eval_type: str = None) -> List[float]:
    #     pass

import asyncio
from typing import List, Tuple
import re
import numpy
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial

# For text similarity scoring
from rouge_score import rouge_scorer
import nltk
from nltk.translate.bleu_score import sentence_bleu

# Optionally used for embedding-based analysis
from sentence_transformers import SentenceTransformer
import torch

# Interface for generation modules (e.g., OpenAI, Hugging Face models)
from mod_generator import BaseGenerator

# Additional prompts for advanced evaluation
from mod_prompts import ANALYZER_INSTRUCTION_PROMPT, ANALYZER_SYSTEM_PROMPT


class FailureDetectorEvaluator(BaseEvaluator):
    """
    A specialized evaluator class that detects potential "failure" responses 
    using regular-expression patterns. It also performs checks for invalid 
    formatting, calculates semantic similarities (ROUGE/BLEU), and can update 
    instruction lists to remove any items that fail.
    """

    def __init__(self, generator: BaseGenerator, max_workers: int = 4):
        """
        :param generator: A text generator interface used for LLM-based evaluations.
        :param max_workers: Maximum number of workers for threading parallelization.
        """
        self.generator = generator

        # Define regex patterns for different types of "failure" signals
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

        # Thread pool executor for async/batched operations
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.num_workers = max_workers
        
        # Scorer for ROUGE-L computations
        self.rouge_scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
        # Optionally, an embedding model can be used (commented out here)
        # self.embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    
    def rouge_tokenize(self, text):
        """
        Tokenize a text string using the internal ROUGE scorer's tokenizer.
        If the text is not a string, it prints the data for debugging.
        """
        if not isinstance(text, str):
            print(text)
        return self.rouge_scorer._tokenizer.tokenize(str(text).lower())
    
    def bleu_tokenize(self, text):
        """
        Tokenize a string or list of strings using NLTK. 
        Prints the text (for debugging) before tokenization.
        """
        if isinstance(text, list):
            text = ' '.join(text)
        print(text)
        return nltk.word_tokenize(str(text).lower())

    def structural_analysis(self, text):
        """
        Perform a simple structural analysis of the text by counting occurrences 
        of specific keywords (if, else if, else, output).
        
        Returns a dict with the counts of each keyword found.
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
        Create a list of n-grams from a tokenized list of words. Defaults to bigrams (n=2).
        For example, ['hello', 'world'] -> [('hello', 'world')] for n=2.
        """
        return list(zip(*[tokens[i:] for i in range(n)]))

    def calc_jaccard_score(self, text_a, text_b, n=2):
        """
        Compute a Jaccard similarity score (intersection over union) 
        for two texts based on their n-grams. 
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
        Calculate the BLEU score using NLTK's sentence_bleu, passing 
        the reference_text and candidate_text as tokenized lists.
        """
        return sentence_bleu(
            [self.bleu_tokenize(reference_text)], 
            self.bleu_tokenize(candidate_text)
        )
    
    def calc_rouge_score(self, reference_text, candidate_text):
        """
        Calculate the F-measure for 'rougeL' between reference_text and candidate_text 
        using the configured 'rouge_scorer'.
        """
        return self.rouge_scorer.score(
            str(reference_text), 
            str(candidate_text)
        )["rougeL"].fmeasure
    
    def is_failure(self, response: str) -> bool:
        """
        Return True if the 'response' matches any of the known failure patterns, 
        such as 'stagnant_pattern', 'loss_pattern', etc.
        """
        return (
            bool(self.stagnant_pattern.search(response)) or
            bool(self.insufficient_pattern.search(response)) or
            bool(self.loss_pattern.search(response)) or
            bool(self.blacklist_pattern.search(response))
        )
    
    def is_invalid(self, response: str) -> bool:
        """
        Return True if the 'response' is considered invalid based on:
        - trailing "that:" 
        - ending with '!' or '?' or lacking a final period.
        """
        requirement = response.strip()
        if re.search(r"that:\s*$", requirement, re.IGNORECASE):
            return True
        if (requirement.endswith('!') or requirement.endswith('?') or not requirement.endswith('.')):
            return True

    async def initial_evaluate(self, batch_metadata, batch_instructions):
        """
        Asynchronously evaluate a batch of instructions by:
        - Detecting "failure" responses and removing them
        - Checking invalid formats and removing them
        Returns updated lists of instructions and metadata.
        """
        # Ensure the executor is active
        if self.executor is None or self.executor._shutdown:
            self.executor = ThreadPoolExecutor(max_workers=self.num_workers)

        loop = asyncio.get_running_loop()
        
        # 1) Detect failures in parallel
        failure_futures = [
            loop.run_in_executor(self.executor, self.is_failure, response)
            for response in batch_instructions
        ]
        evaluation_results = await asyncio.gather(*failure_futures)

        # Remove failed instructions
        for idx, (generated_instruction, is_not_valid) in enumerate(zip(batch_instructions, evaluation_results)):
            if is_not_valid:
                batch_instructions.pop(idx)
                batch_metadata.pop(idx)
        
        # 2) Detect invalid instructions in parallel
        invalid_futures = [
            loop.run_in_executor(self.executor, self.is_invalid, response)
            for response in batch_instructions
        ]
        evaluation_results = await asyncio.gather(*invalid_futures)

        # Remove invalid instructions
        for idx, (generated_instruction, is_not_valid) in enumerate(zip(batch_instructions, evaluation_results)):
            if is_not_valid:
                batch_instructions.pop(idx)
                batch_metadata.pop(idx)
        
        return batch_instructions, batch_metadata
    
    async def post_process(self, batch_metadata, batch_instruction, all_instructions):
        """
        Compute average ROUGE similarity scores for each instruction in 'batch_instruction' 
        compared to every item in 'all_instructions'. Store the results under 'measures' 
        in 'batch_metadata'.
        """
        loop = asyncio.get_event_loop()
        for idx, (metadata, instruction) in enumerate(zip(batch_metadata, batch_instruction)):
            # Debug checks if instruction is a string
            if not isinstance(instruction, str):
                print('in instruction')
                print(instruction)
                print(type(instruction))
            
            # Debug checks for type of each instruction in 'all_instructions'
            for cur_inst in all_instructions:
                if not isinstance(cur_inst, str):
                    print('in all instructions')
                    print(cur_inst)
                    print(type(cur_inst))

            # Use partial to prepare arguments for parallel calls
            rouge_futures = [
                loop.run_in_executor(
                    self.executor,
                    partial(self.calc_rouge_score, str(existing_instruction), str(instruction))
                )
                for existing_instruction in all_instructions
            ]
            rouge_scores = await asyncio.gather(*rouge_futures)
            
            # If needed, BLEU or Jaccard might be computed similarly 
            measures = {'rouge': numpy.mean(rouge_scores)}
            batch_metadata[idx]['measures'] = measures
        
        return batch_metadata, batch_instruction

    async def get_llm_eval(self, instruction: str, response: str) -> Union[float, Exception]:
        """
        Use the stored generator to obtain an LLM-based evaluation of 
        'response' vs. 'instruction', using a specialized prompt.
        Returns the raw LLM response or 'VOIDVOID' on exception.
        """
        analyser_instruction_prompt = ANALYZER_INSTRUCTION_PROMPT
        try:
            result = await self.generator.agenerate(
                prompt_or_messages=analyser_instruction_prompt.format(instruction=instruction, response=response),
                system_prompt=ANALYZER_SYSTEM_PROMPT,
            )
            return result
        except Exception as e:
            print(f"Error in LLM evaluation: {e}")
            return "VOIDVOID"
    
    async def get_rouge_eval(self, instruction_data, responses: List[str]):
        """
        Asynchronously compute ROUGE-L scores for a set of 'responses' compared 
        to pre-tokenized instruction data in 'instruction_data'.

        Returns a tuple (processed_instruction_metadata, processed_instruction_data),
        where the first is a list of mean ROUGE scores and the second is the list 
        of instructions retained.
        """
        processed_instruction_data = []
        processed_instruction_metadata = []

        loop = asyncio.get_event_loop()
        with self.executor as executor:
            for instruction_to_be_processed in responses:
                # Tokenize the candidate instruction
                new_instruction_tokens = self.rouge_tokenize(str(instruction_to_be_processed))
                
                # For each set of tokens in instruction_data, compute partial ROUGE.
                rouge_futures = [
                    loop.run_in_executor(
                        executor, 
                        partial(rouge_scorer._score_lcs, new_instruction_tokens), 
                        tokens
                    )
                    for tokens in instruction_data.all_instruction_tokens
                ]
                
                # Gather the results; each result is a scoring object
                rouge_scores = await asyncio.gather(*rouge_futures)
                fmeasures = [score.fmeasure for score in rouge_scores if hasattr(score, 'fmeasure')]
                
                # If the best match is not above a threshold, we keep it
                if not fmeasures or max(fmeasures) <= 0.8:
                    processed_instruction_data.append(instruction_to_be_processed)
                    processed_instruction_metadata.append(float(numpy.mean(fmeasures)))

        return processed_instruction_metadata, processed_instruction_data

    async def evaluate(self, instruction_data, responses: List[str], eval_type: str = None):
        """
        Generic evaluation method that either uses:
        - LLM-based scoring ('llm'),
        - ROUGE-based scoring ('rouge'),
        or raises an error if an unknown type is specified.
        """
        if self.executor is None or self.executor._shutdown:
            self.executor = ThreadPoolExecutor(max_workers=self.num_workers)

        if eval_type == "llm":
            # Evaluate with an LLM in parallel
            scores = await asyncio.gather(
                *[self.get_llm_eval(instruction, response) 
                  for instruction, response in zip(instruction_data, responses)]
            )
            return scores
        
        elif eval_type == "rouge":
            # Evaluate using ROUGE
            metadata, scores = await self.get_rouge_eval(instruction_data, responses)
            return metadata, scores
        
        else:
            raise ValueError("evaluation type not mentioned")