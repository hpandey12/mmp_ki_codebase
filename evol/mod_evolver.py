from abc import ABC, abstractmethod

class BaseEvolver(ABC):
    @abstractmethod
    def evolve(self, instruction):
        pass


import asyncio
import numpy
from typing import List, Dict, Any
from mod_prompts import Mutation, EVOLVE_PROMPT, EVOLVE_SYSTEM_PROMPT, EVOL_USER_PROMPT, EVOL_SYS_PROMPT, FUSION_FUSION_AA
from mod_generator import BaseGenerator

class Evolver(BaseEvolver):
    def __init__(self, generator: BaseGenerator) -> None:
        """
        Initialize the Evolver with a generator that handles text generation.
        :param generator: An instance of a class that inherits from BaseGenerator.
        """
        self.generator = generator
    
    async def evolve(self, requirement) -> str:
        """
        Evolve a single requirement (instruction) once using a random mutation strategy.
        Returns a tuple containing:
          1) (requirement, mutation chosen)
          2) The evolved (mutated) response produced by the generator
        """
        try:
            # Randomly pick a mutation strategy from the Mutation enum/list
            mutation = numpy.random.choice(Mutation)
            stage = (requirement, mutation)

            # Prepare a prompt for the generation model using the chosen mutation
            prompt_under_construction = EVOL_USER_PROMPT
            prompt_under_construction = prompt_under_construction.format(
                evolution_strategy = mutation.value.strip(), 
                requirements = requirement
            )
            
            # Build the message list for the generator
            prompt = [{"role": "user", "content": prompt_under_construction}]
            
            # Use the asynchronous generator method to get the evolved text
            response = await self.generator.agenerate(
                prompt_or_messages=prompt, 
                system_prompt=EVOL_SYS_PROMPT
            )
            
            # Return the stage info and the response
            return stage, response

        except Exception as e:
            # If an error happens, print it and return None
            print(f"Error in evolve: {e}")
            return None
  
    async def evolve_async(self, batch, evol_epochs: int, evol_type: str = 'DEPTH'):
        """
        Apply the evolve method to a batch of instructions over a given number 
        of epochs (evol_epochs). Each epoch evolves the instructions one step 
        further. This can be done in parallel.
        
        :param batch: List of instructions to evolve
        :param evol_epochs: Number of times each instruction will be mutated
        :param evol_type: Strategy for applying the results of each mutation 
                          - 'DEPTH' replaces the instructions with evolved ones
        :return: A tuple (evol_history, results):
                 - evol_history tracks intermediate evolution stages and final results
                 - results is the final list of evolved instructions
        """
        results = []
        
        # evol_history keeps track of each instruction through its evolution
        evol_history = []
        for instruction in batch:
            evol_history.append({
                'generated_instruction': None,     # The final instruction after evolution
                'generation_type': 'evol',        # Identifies this as an evolution process
                'parent_instruction': instruction,# The original instruction
                'number_of_epochs': evol_epochs,  # How many times we mutate
                'zwischen_evolutions': []         # Intermediate evolution steps
            })
        functioning_instruction_list = batch
        
        # Perform the evolution process for the specified number of epochs
        for i in range(evol_epochs):
            # Create async tasks for each instruction in the list
            tasks = [self.evolve(requirement) for requirement in functioning_instruction_list]
            # Execute them concurrently
            task_results = await asyncio.gather(*tasks)

            # 'stage_history' is the list of (original_instruction, mutation)
            # 'evolved_responses' is the list of generated new instructions
            stage_history, evolved_responses = zip(*task_results)

            # Convert the responses into a list, safely replace quotes
            evolved_responses = list(evolved_responses)
            evolved_responses = [item.replace('"', "'") for item in evolved_responses]
            
            # Log each intermediate evolution step in the history
            for idx, (instruction, evolution_type) in enumerate(stage_history):
                evol_history[idx]['zwischen_evolutions'].append({
                    'evolution': evolution_type, 
                    'instruction': instruction
                })
            
            # Update or accumulate the results depending on the evolution strategy
            if evol_type == 'DEPTH':
                # 'DEPTH' replaces the functioning list with the newly evolved instructions
                functioning_instruction_list = evolved_responses
     
        # After we've completed all epochs, we store the final results
        results.extend(evolved_responses)
        for idx, result in enumerate(results):
            evol_history[idx]['generated_instruction'] = result

        # Return the entire history of evolutions and the final instructions
        return evol_history, results
    
    async def evolve_fusion(self, instruction_list: List[str]):
        """
        Merge or "fuse" two instructions together into a single instruction, 
        presumably by some specialized prompt in 'FUSION_FUSION_AA'.
        
        :param instruction_list: A list of at least two instructions
                                 (the code expects the first two elements).
        :return: A single fused instruction string returned by the generator.
        """
        # Construct the prompt from the two instructions
        prompt = FUSION_FUSION_AA.format(
            instruction1 = instruction_list[0], 
            instruction2 = instruction_list[1]
        )
        
        # Generate a fused result asynchronously
        return await self.generator.agenerate(
            prompt_or_messages=prompt, 
            system_prompt=EVOLVE_SYSTEM_PROMPT
        )