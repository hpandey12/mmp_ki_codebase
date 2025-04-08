import random
import re
import asyncio
from typing import List, Any, Dict, Tuple
from mod_generator import OpenAIGenerator
from mod_evaluator import FailureDetectorEvaluator
from mod_database import DataBase
from mod_prompts import INSTRUCT_SYSTEM_PROMPT, INSTRUCT_PROMPT


class Instruckt:
    def __init__(self, components: Dict[str, Any]):
        self.components = components
        self.generated_instructions = []
        self.generated_instruction_tokens = []
        

    def initialise_batch(self, database: DataBase) -> List[Any]:
        batch_inputs = []
        for _ in range(database.decoded_experiment_args['request_batch_size']):
            prompt_instructions = random.sample(database.machine_instruction_data, min(int(database.decoded_experiment_args['num_machine_generated_prompts']), len(database.machine_instruction_data)))
            prompt_instructions += random.sample(database.seed_instruction_data, int(database.decoded_experiment_args['num_prompt_instructions']) - len(prompt_instructions))

            random.shuffle(prompt_instructions)

            #system_prompt = INSTRUCT_SYSTEM_PROMPT
            prompt = INSTRUCT_PROMPT
            examples = ''
            for idx, instruction in enumerate(prompt_instructions):
                instruction = re.sub(r"\s+", " ", instruction).strip().rstrip(":")
                examples += f"{idx+1}. {instruction}\n"
            
            prompt = prompt.format(in_context_examples = examples, num_generations = database.decoded_experiment_args['request_batch_response'])
            batch_inputs.append(prompt)
        return batch_inputs

    async def generate_response_async(self, batch_inputs: List[str]):
        async def generate_single(prompt: str) -> str:
            return await self.components['generator'].agenerate(prompt= prompt, system_prompt= INSTRUCT_SYSTEM_PROMPT)
        
        # Run all generate_single tasks concurrently
        tasks = [generate_single(prompt) for prompt in batch_inputs]
        responses = await asyncio.gather(*tasks)
    	
        results = []
        for response in responses:
            lines = response.splitlines()
            result = [line for line in lines if re.match(r'^\d+', line)]
            result = [re.split(r'^\d+\.', result)[-1].strip() for result in result]
            results.extend(result)
        return results
    
    async def post_process_batch_response_async(self, responses: List[str], instruction_database: DataBase) -> Tuple[List[Any], List[Any]]:
        processed_instruction_data = []
        
        evaluation_results = await self.components['evaluator'].initial_evaluate(responses)
        for response, is_valid in zip(responses, evaluation_results):
            if not is_valid:
                processed_instruction_data.append(response)

        processed_metadata, processed_results = await self.components['evaluator'].evaluate(instruction_data= instruction_database, responses= processed_instruction_data, eval_type= 'rouge')
        
        metadata = []
        for instruction, score in zip(processed_results, processed_metadata):
            temp_history = {
                'generated_instruction': instruction,
                'generation_type': 'self-instruct',
                'average_similarity_score': score
            }
            metadata.append(temp_history)
        instruction_database.buffer_instruction_data = processed_results
        return metadata, processed_results
        
   

   
    
  

            
            
