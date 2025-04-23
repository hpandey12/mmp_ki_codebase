import asyncio
import random
from typing import List, Dict, Any
from mod_generator import OpenAIGenerator
from mod_evaluator import FailureDetectorEvaluator
from mod_database import DataBase


class Evol:
    def __init__(self, components: Dict[str, Any]):
        self.components = components
    
    def initialise_batch(self, database: DataBase) -> List[Any]:
        batch_inputs = []
        for _ in range(database.decoded_experiment_args['request_batch_size']):
            instructions = random.sample(database.machine_instruction_data, min(int(database.decoded_experiment_args['num_machine_prompt_examples']), len(database.machine_instruction_data)))
            instructions += random.sample(database.seed_instruction_data, min(int(database.decoded_experiment_args['num_human_prompt_examples']), len(database.machine_instruction_data)))

            random.shuffle(instructions)
            batch_inputs.append(instructions)
        
        instruction_list = []
        for b in batch_inputs:
            [instruction_list.append(instruction) for instruction in b]
        return instruction_list

    async def evolve_batch_async(self, instruction_list: List[str], evolving_method: List[str] = None, evol_epochs: int = 2, evol_type: str = "DEPTH"):
        results = []
        temp_history = []

        async def evolve_single(instruction: str):
            mutation, prompt = self.components['evolver'].evolution_instruction_generation(instruction)
            response = await self.components['evolver'].evolve_async(evolving_method = prompt)
            stage = (instruction, mutation)
            return stage, response

        functioning_instruction_list = instruction_list
        for i in range(evol_epochs):
            tasks = [evolve_single(instruction) for instruction in functioning_instruction_list]
            task_results = await asyncio.gather(*tasks)

            # Unpack stage history and responses
            stage_history, temp_evolved_responses = zip(*task_results)

            # Convert temp_evolved_responses to list and replace quotes
            evolved_responses = list(temp_evolved_responses)
            temp_evolved_responses = [item.replace('"', "'") for item in temp_evolved_responses]

            # Update the functioning list or accumulate results based on evol_type
            if evol_type == 'DEPTH':
                functioning_instruction_list = temp_evolved_responses
            elif evol_type == 'BREADTH':
                functioning_instruction_list = instruction_list
                [results.append(item) for item in temp_evolved_responses]
            
            # Store the stage history for each epoch
            temp_history.append(list(stage_history))
            

        if evol_type == 'DEPTH':
            [results.append(item) for item in temp_evolved_responses]

        # Initialize the history list
        history = []
        if evol_type == "DEPTH":
        # Enumerate through results and original instructions
            for idx, (result, instruction) in enumerate(zip(results, instruction_list)):
                instruction_history = {
                    'generated_instruction': result,
                    'generation_type': 'evol',
                    'original_instruction': instruction,
                    'number_of_epochs': evol_epochs,
                    'zwischen_evolutions': []  # This is where intermediate stages are stored
                }
                # If evolving by DEPTH, add all intermediate evolutions for each epoch
                for evol_number in range(evol_epochs):
                    try:
                        # Attempt to append the stage history for this epoch and index
                        instruction_history['zwischen_evolutions'].append(temp_history[evol_number][idx])
                    except IndexError as e:
                        print(f"IndexError at epoch {evol_number} for index {idx}: {e}")
                        print(f"temp_history size: {len(temp_history)}, current epoch size: {len(temp_history[evol_number])}")
            
            # Add to the overall history list
                history.append(instruction_history)

        if evol_type == 'BREADTH':
            temptemp_history = []
            for items in temp_history:
                [temptemp_history.append(item) for item in items]

            temptemp_instruction_list = []
            for i in range(evol_epochs):
                [temptemp_instruction_list.append(instruction) for instruction in instruction_list]
            
            for idx, (result, instruction) in enumerate(zip(results, temptemp_instruction_list)):
                instruction_history = {
                    'generated_instruction': result,
                    'generation_type': 'evol',
                    'original_instruction': instruction,
                    'number_of_epochs': evol_epochs,
                    'zwischen_evolutions': []  # This is where intermediate stages are stored
                }
                try:
                    # Attempt to append the stage history for this epoch and index
                    instruction_history['zwischen_evolutions'].append(temptemp_history[idx])
                except IndexError as e:
                    print(f"IndexError at epoch {evol_number} for index {idx}: {e}")
                    print(f"temp_history size: {len(temp_history)}, current epoch size: {len(temp_history[evol_number])}")
            
            # Add to the overall history list
                history.append(instruction_history)

        return history, results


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
        
    async def post_process_batch_response_async(self, original_instruction_data: DataBase, evolved_instructions: List[str], evol_metadata_history, eval_type: str = 'rouge', threshold_score: float = 0.45):
        initial_filtered_list = []
        #initial_filtered_list = evolved_instructions
        original_instructions = original_instruction_data.buffer_instruction_data
        
        evaluation_results = await self.components['evaluator'].initial_evaluate(evolved_instructions)
        #print(evaluation_results)

        for idx, (response, is_valid) in enumerate(zip(evolved_instructions, evaluation_results)):
            if not is_valid:
                initial_filtered_list.append(response)

        if eval_type == 'llm':
            scores = await self.components['evaluator'].evaluate(instructions = original_instruction_data.buffer_instruction_data, responses = initial_filtered_list)#, eval_type = 'llm')
            
            resultants = []
            for score, response in zip(scores, initial_filtered_list):
                if float(score) < threshold_score:
                    resultants.append(response)
            return resultants

        elif eval_type == 'rouge':
            processed_metadata, processed_results = await self.components['evaluator'].evaluate(instruction_data= original_instruction_data, responses= initial_filtered_list, eval_type= 'rouge')
            #print("length of list of initial generated instructions: " + str(len(instruction_data)))
        
        metadata = []
        for metadatum in zip(evol_metadata_history, processed_metadata):
            if len(metadatum) == 2:
                evol_history, score = metadatum
                temp_dict = {'average_similarity_score': score}
                if evol_history["generated_instruction"] in processed_results:
                    metadata.append({**evol_history, **temp_dict})
            else:
                print(f"Unexpected entry format: {metadatum}")

        return metadata, processed_results