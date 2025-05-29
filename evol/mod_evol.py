# This module provides functionality for "evolving" or transforming instructions
# in batches. It can create initial batches from a database, perform multiple 
# evolution passes, or fuse sets of instructions.

import asyncio
import random
import re
import numpy
from typing import List, Dict, Any

# Import components from other modules:
from mod_generator import OpenAIGenerator
from mod_evaluator import FailureDetectorEvaluator
from mod_database import DataBase
from mod_prompts import (
    EVOL_SYS_PROMPT,
    EVOL_USER_PROMPT,
    INST_SYS_PROMPT,
    INSTRUCT_PROMPT,
    INSTRUCT_PROMPT2,
    Mutation
)

class Evol:
    """
    The Evol class initializes with a dictionary of components (e.g., a generator, evaluator),
    provides methods to create and evolve batches of instructions, and can also fuse multiple instructions.
    """
    def __init__(self, components: Dict[str, Any]):
        """
        Store references to various components (e.g., evolver, evaluator) passed in as a dictionary.
        :param components: A dictionary containing instances of classes needed for evolution (e.g., 'evolver').
        """
        self.components = components

    def initialise_batch(self, noInstruckt: bool, batch_in: List[str], database: DataBase) -> List[Any]:
        """
        Creates an initial batch of instruction sets. Each 'batch_in' element is cleaned and possibly
        combined with machine or human examples from the 'database', if available.

        :param noInstruckt: If True, pulls from machine/human data in the database. 
                            If False, uses externally provided instructions 'batch_in'.
        :param batch_in: A list of instructions (when noInstruckt=False) or dummy placeholders (noInstruckt=True).
        :param database: A DataBase instance providing additional instructions/examples.
        :return: A list of lists containing formatted instruction sets ready for evolution.
        """
        def format_in_context_examples(prompt_example_instructions):
            """
            Helper function to remove extra whitespace, random colons, 
            and format each example for further processing.
            """
            temp_content = []
            for idx, context_example in enumerate(prompt_example_instructions):
                context_example = re.sub(r"\s+", " ", context_example).strip().rstrip(":")
                temp_content.append(f"{context_example}\n")
            return temp_content
    
        batch_inputs = []
        buffer_examples = []
        
        # We create as many sets as 'request_batch_size' indicates 
        # (taken from database.decoded_experiment_args)
        for _ in range(database.decoded_experiment_args['request_batch_size']):
            requirement_list = []
            
            # If noInstruckt is True, gather instructions from the database
            if noInstruckt and database:
                # Randomly draw some machine instructions
                machine_requirements = random.sample(
                    database.machine_instruction_data,
                    min(
                        int(database.decoded_experiment_args['num_machine_prompt_examples']),
                        len(database.machine_instruction_data)
                    )
                )
                
                # Choose some human instruction/output pairs and extract just the instructions
                human_reqs_zip = list(zip(database.seed_instruction_data, database.seed_output_data))
                human_reqs_random_samples = random.sample(
                    human_reqs_zip,
                    min(
                        int(database.decoded_experiment_args['num_human_prompt_examples']),
                        len(database.seed_instruction_data)
                    )
                )
                human_requirements, human_code_examples = zip(*human_reqs_random_samples)
                human_requirements = list(human_requirements)

                # Add these code examples to a buffer (for context)
                buffer_examples += list(human_code_examples)

                # Merge human and machine instructions, then shuffle
                requirement_list = machine_requirements + human_requirements
                random.shuffle(requirement_list)
            
            # If noInstruckt is False, use the provided batch_in directly
            elif not noInstruckt and batch_in and database == None:
                requirement_list = batch_in[_]

            # Format each instruction into a user-friendly context string
            batch_inputs.append(format_in_context_examples(requirement_list))

        # If we pulled from the database, store the buffer of examples in database.buffer_context_data
        if noInstruckt:
            database.buffer_context_data = []
            database.buffer_context_data = buffer_examples
        
        return batch_inputs
    

    async def evolve_batch_async(self, batch_inputs, evol_epochs, evol_type='DEPTH'):
        """
        Asynchronously evolve a list of instruction sets. Each batch in 'batch_inputs' 
        is passed to the 'evolver' component for multiple epochs.

        :param batch_inputs: A list of lists (batches) of instructions.
        :param evol_epochs: Number of times to mutate each instruction in a batch.
        :param evol_type: Strategy for cumulative evolution (e.g., 'DEPTH' replaces batch with new instructions).
        :return: A tuple (batch_history, batch_results), representing
                 the entire history of the evolutions and the final evolved instructions.
        """
        batch_results = []
        batch_history = []
        
        # Process each batch in batch_inputs
        for idx, batch in enumerate(batch_inputs):
            print('starting batch evolution: ', idx+1)

            # Use the Evolver's evolve_async method, which returns (history, results)
            history, results = await self.components['evolver'].evolve_async(batch, evol_epochs, evol_type)

            batch_results.append(results)
            batch_history.append(history)
        
        return batch_history, batch_results
    

    async def evolve_fusion_async(self, instruction_list: List[str], num_fusions: int = 5):
        """
        Asynchronously generate fused instructions from pairs of instructions sampled 
        from 'instruction_list' multiple times.

        :param instruction_list: A list of instructions from which we sample pairs to fuse.
        :param num_fusions: The number of fused instructions to generate.
        :return: A tuple (fusion_metadata, fusion_responses), containing 
                 metadata about each fusion and the fused instruction strings themselves.
        """
        fusion_metadata = []
        fusion_responses = []

        # Define a local async function for fusing a pair of instructions
        async def fuse_single(instruction_list: List[str]):
            # EvolveFusion merges the first two instructions in the list
            response = await self.components['evolver'].evolve_fusion(instruction_list=instruction_list)
            metadata = {
                'generated_instruction': response,
                'generation_type': 'fusion',
                'original_instruction': instruction_list,
            }
            return metadata, response

        # Repeat the fusion process 'num_fusions' times
        for id in range(num_fusions):
            # Randomly pick 2 instructions from the input list
            temp_inst_list = random.sample(instruction_list, 2)
            metadata, response = await fuse_single(instruction_list=temp_inst_list)
            fusion_metadata.append(metadata)
            fusion_responses.append(response)
        
        return fusion_metadata, fusion_responses