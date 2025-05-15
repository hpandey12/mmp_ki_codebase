import asyncio
import random
import re
import numpy
from typing import List, Dict, Any
from mod_generator import OpenAIGenerator
from mod_evaluator import FailureDetectorEvaluator
from mod_database import DataBase
from mod_prompts import EVOL_SYS_PROMPT, EVOL_USER_PROMPT, INST_SYS_PROMPT, INSTRUCT_PROMPT, INSTRUCT_PROMPT2
from mod_prompts import Mutation

class Evol:
    def __init__(self, components: Dict[str, Any]):
        self.components = components

    def initialise_batch(self, noInstruckt: bool, batch_in: List[str], database: DataBase) -> List[Any]:
        def format_in_context_examples(prompt_example_instructions):
            temp_content = []  
            for idx, context_example in enumerate(prompt_example_instructions):
                context_example = re.sub(r"\s+", " ", context_example).strip().rstrip(":")
                temp_content.append(f"{context_example}\n") #{idx+1}. 
            return temp_content
    
        batch_inputs = []
        buffer_examples = []
        for _ in range(database.decoded_experiment_args['request_batch_size']):
            requirement_list = []
            if noInstruckt and database:
                machine_requirements = random.sample(database.machine_instruction_data, min(int(database.decoded_experiment_args['num_machine_prompt_examples']), len(database.machine_instruction_data)))
                
                human_reqs_zip = list(zip(database.seed_instruction_data, database.seed_output_data))
                human_reqs_random_samples = random.sample(human_reqs_zip, min(int(database.decoded_experiment_args['num_human_prompt_examples']), len(database.seed_instruction_data)))
                human_requirements, human_code_examples = zip(*human_reqs_random_samples)
                human_requirements = list(human_requirements)
                buffer_examples += list(human_code_examples)

                requirement_list = machine_requirements + human_requirements
                random.shuffle(requirement_list)
            
            elif not noInstruckt and batch_in and database == None:
                requirement_list = batch_in[_]
            #print(requirement_list)
            batch_inputs.append(format_in_context_examples(requirement_list))

        if noInstruckt:
            database.buffer_context_data = []
            database.buffer_context_data = buffer_examples
        return batch_inputs
    

    async def evolve_batch_async(self, batch_inputs, evol_epochs, evol_type = 'DEPTH'):
        batch_results = []
        batch_history = []
        for idx, batch in enumerate(batch_inputs):
            print('starting batch evolution: ', idx+1)
            history, results = await self.components['evolver'].evolve_async(batch, evol_epochs, evol_type)
            batch_results.append(results)
            batch_history.append(history)
        return batch_history, batch_results
    

    async def evolve_fusion_async(self, instruction_list: List[str], num_fusions: int = 5):
        fusion_metadata = []
        fusion_responses = []
        async def fuse_single(instruction_list: List[str]):
            response = await self.components['evolver'].evolve_fusion(instruction_list= instruction_list)
            metadata = {
                'generated_instruction': response,
                'generation_type': 'fusion',
                'original_instruction': instruction_list,
            }
            return metadata, response

        for id in range(num_fusions):
            temp_inst_list = random.sample(instruction_list, 2)
            metadata, response = await fuse_single(instruction_list= temp_inst_list)
            fusion_metadata.append(metadata)
            fusion_responses.append(response)
        
        return fusion_metadata, fusion_responses