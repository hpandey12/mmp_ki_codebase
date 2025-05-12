import random
import re
import asyncio
from typing import List, Any, Dict, Tuple
from mod_generator import OpenAIGenerator
from mod_evaluator import FailureDetectorEvaluator
from mod_database import DataBase
from mod_prompts import INST_SYS_PROMPT, INSTRUCT_SYSTEM_PROMPT0, INSTRUCT_PROMPT, INSTRUCT_PROMPT2, INSTRUCT_SYSTEM_PROMPT, INSTRUCT_PROMPT0, INSTRUCT_PROMPT


class Instruckt:
    def __init__(self, components: Dict[str, Any]):
        self.components = components
        self.generated_instructions = []
        self.generated_instruction_tokens = []
        
    #this prepares a batch of prompts containing the task instructions, in context examples, and the number of desired outputs.
    #last element of the batch is the system prompt
    def initialise_batch(self, database: DataBase, modify_prompt = False) -> List[Any]:
        def format_in_context_examples(prompt_example_instructions):
            temp_content = ''
            for idx, context_example in enumerate(prompt_example_instructions):
                context_example = re.sub(r"\s+", " ", context_example).strip().rstrip(":")
                temp_content += f"{idx+1}. {context_example}\n"
            return temp_content
        database.buffer_context_data = []
        batch_inputs = []
        buffer_examples = []
        for _ in range(database.decoded_experiment_args['request_batch_size']):
            machine_prompt_examples = random.sample(database.machine_instruction_data, min(int(database.decoded_experiment_args['num_machine_prompt_examples']), len(database.machine_instruction_data)))
            human_examples_zip = list(zip(database.seed_instruction_data, database.seed_output_data))
            human_prompt_random_samples = random.sample(human_examples_zip, min(int(database.decoded_experiment_args['num_human_prompt_examples']), len(database.seed_instruction_data)))
            human_prompt_examples, human_code_examples = zip(*human_prompt_random_samples)
            human_prompt_examples = list(human_prompt_examples)
            
               
            system_prompt = INST_SYS_PROMPT
            
            if not modify_prompt:
                prompt_example_instructions = machine_prompt_examples + human_prompt_examples
                random.shuffle(prompt_example_instructions)
                prompt_under_construction = INSTRUCT_PROMPT
                examples = format_in_context_examples(prompt_example_instructions)
                prompt_under_construction = prompt_under_construction.format(in_context_examples = examples, num_generations = database.decoded_experiment_args['request_batch_response'])
                prompt = [{"role": "user", "content": prompt_under_construction}]
            
            else:
                def format_message(examples):
                    prompt_under_construction = [{"role": "user", "content": INSTRUCT_PROMPT2.format(num_generations = len(examples))}]
                    prompt_under_construction = prompt_under_construction + [{"role": "assistant", "content": format_in_context_examples(examples)}]
                    return prompt_under_construction
                
                prompt = []
                machine_example_prompt = []
                human_example_prompt = []
                if machine_prompt_examples:
                    machine_example_prompt = format_message(machine_prompt_examples)
                if human_prompt_examples:
                    human_example_prompt = format_message(human_prompt_examples)
                
                prompt = machine_example_prompt + human_example_prompt
                prompt += [{"role": "user", "content": INSTRUCT_PROMPT2.format(num_generations = database.decoded_experiment_args['request_batch_response'])}]
            
            batch_inputs.append(prompt)
        batch_inputs.append(system_prompt)
        database.buffer_context_data = buffer_examples
        return batch_inputs
        
    async def generate_response_async(self, batch_inputs: List[str]):
        async def generate_single(messages: List[Dict[str, str]], system_prompt: str) -> str:
            return await self.components['generator'].agenerate(prompt_or_messages= messages, system_prompt= system_prompt)
            #return await self.components['generator'].agenerate(prompt= prompt, system_prompt= system_prompt)
        
        # Run all generate_single tasks concurrently
        system_prompt = batch_inputs.pop(-1)
        tasks = [generate_single(prompt, system_prompt) for prompt in batch_inputs]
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
        
   

   
    
  

            
            
