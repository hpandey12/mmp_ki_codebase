from abc import ABC, abstractmethod

class BaseEvolver(ABC):
    @abstractmethod
    def evolve(self, instruction, evolving_method):
        pass


import asyncio
import numpy
from typing import List, Dict, Any
from mod_prompts import Mutation, EVOLVE_PROMPT, EVOLVE_SYSTEM_PROMPT, FUSION_FUSION_AA
from mod_generator import BaseGenerator

class Evolver(BaseEvolver):
    def __init__(self, generator: BaseGenerator) -> None:
        self.generator = generator
    
    def evolution_instruction_generation(self, instruction: str, evolving_method: str = None): ##CAN HAVE FUNCTIONALITY TO EXPLICITLY TAKE EVOLUTION METHOD
        if evolving_method == None:
            mutation = numpy.random.choice(Mutation)
        else:
            mutation = evolving_method
        #print('Chosen method: ' + str(mutation.name))
        new_method = EVOLVE_PROMPT.format(methods = mutation.value.strip(), instruction = instruction)
        return str(mutation.name), new_method
    
    async def evolve_async(self, instruction: str = None, evolving_method: str = None) -> str:
        if evolving_method == None:
            _, evol_prompt = self.evolution_instruction_generation(instruction)
        else:
            evol_prompt = evolving_method
        return await self.generator.agenerate(prompt_or_messages= evol_prompt, system_prompt= EVOLVE_SYSTEM_PROMPT)

    
    async def evolve_fusion(self, instruction_list: List[str]):
        prompt = FUSION_FUSION_AA.format(instruction1 = instruction_list[0], instruction2 = instruction_list[1])
        return await self.generator.agenerate(prompt_or_messages= prompt, system_prompt= EVOLVE_SYSTEM_PROMPT)
    
    def evolve(self, instruction: str, evolving_method: str = None, n: int = 1) -> List[str]:
        return asyncio.run(self.evolve_async(instruction, evolving_method, n))
    