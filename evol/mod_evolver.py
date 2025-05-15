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
        self.generator = generator
    
    async def evolve(self, requirement) -> str:
        try:
            mutation = numpy.random.choice(Mutation)
            stage = (requirement, mutation)
            prompt_under_construction = EVOL_USER_PROMPT
            prompt_under_construction = prompt_under_construction.format(evolution_strategy = mutation.value.strip(), requirements = requirement)
            prompt = [{"role": "user", "content": prompt_under_construction}]
            #print('prompt:', prompt)
            response = await self.generator.agenerate(prompt_or_messages= prompt, system_prompt= EVOL_SYS_PROMPT)
            return stage, response
        except Exception as e:
            print(f"Error in evolve: {e}")
            return None
  
    async def evolve_async(self, batch, evol_epochs: int, evol_type: str = 'DEPTH'):
        results = []

        evol_history = []
        for instruction in batch:
            evol_history.append({
                'generated_instruction': None,
                'generation_type': 'evol',
                'parent_instruction': instruction,
                'number_of_epochs': evol_epochs,
                'zwischen_evolutions': []  # This is where intermediate stages are stored       
            })
        functioning_instruction_list = batch
        
        for i in range(evol_epochs):
            #print('evolution epoch:', i+1)
            tasks = [self.evolve(requirement) for requirement in functioning_instruction_list]
            task_results = await asyncio.gather(*tasks)

            # Unpack stage history and responses
            stage_history, evolved_responses = zip(*task_results)

            # Convert temp_evolved_responses to list and replace quotes
            evolved_responses = list(evolved_responses)
            evolved_responses = [item.replace('"', "'") for item in evolved_responses]
            

            for idx, (instruction, evolution_type) in enumerate(stage_history):
                    evol_history[idx]['zwischen_evolutions'].append(
                        {'evolution': evolution_type, 
                         'instruction': instruction}
                        )
            
            # Update the functioning list or accumulate results based on evol_type
            if evol_type == 'DEPTH':
                functioning_instruction_list = evolved_responses
     
        results.extend(evolved_responses)
        for idx, result in enumerate(results):
            evol_history[idx]['generated_instruction'] = result

        return evol_history, results
    

    async def evolve_fusion(self, instruction_list: List[str]):
        prompt = FUSION_FUSION_AA.format(instruction1 = instruction_list[0], instruction2 = instruction_list[1])
        return await self.generator.agenerate(prompt_or_messages= prompt, system_prompt= EVOLVE_SYSTEM_PROMPT)
    