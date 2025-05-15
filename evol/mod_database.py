from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Sequence, Union
import dataclasses
import os
import shutil
import json
import pandas
import random
import io
import asyncio
import re
from rouge_score import rouge_scorer
from datetime import datetime
from mod_dataclasses import ExperimentDecodingArguments, OpenAIDecodingArguments
from mod_generator import OpenAIGenerator

from mod_evaluator import FailureDetectorEvaluator
from mod_prompts import INSTRUCT_PROMPT, OUTPUT_SYSTEM_PROMPT, OUTPUT_GENERATION_PROMPT


class DataBase:
    def __init__(self, experiment_args: ExperimentDecodingArguments, llm_args: OpenAIDecodingArguments, components: Dict[str, Any]):
        self.decoded_experiment_args = {
                    **experiment_args.__dict__,
                    **llm_args.__dict__
        }
        self.components = components
        self.experiment_details_text = None
        self.output_directory = None
        self.output_write_directory = None  ### If answers should be written somewhere else
        self.seed_tasks_path = None
        self.seed_instruction_data = []
        self.seed_output_data = []
        self.evolution_instruction_data = []
        self.machine_instruction_data = []
        self.all_instructions = []
        self.all_instruction_tokens = []
        self.generated_instruction_metadata = []
        self.buffer_instruction_data = []
        self.buffer_context_data = []
    
    def convert_excel_to_jsonl(self):
        def convert_to_single_line(text):
            return text.replace('\n', '\\n')
        
        today = str(datetime.now().strftime('[%Y-%m-%d]_[%H_%M]'))
        input_file_path = self.decoded_experiment_args['xlsx_path']
        
        instructExperimentName = self.decoded_experiment_args['experiment_name'] + "_" + today
        self.output_directory = os.path.join(os.getcwd(), "Trial_" + instructExperimentName)
        output_file_path = os.path.join(self.output_directory, 'seed_tasks.jsonl')
        
        df = pandas.read_excel(input_file_path, names = ['instruction', 'output'])
        #print(df['instruction'].loc[0])
        df['instruction'] = df['instruction'].apply(convert_to_single_line)
        #print(df['instruction'].loc[0])
        df['output'] = df['output'].apply(convert_to_single_line)
        df = df.sample(frac=1)

        if not os.path.exists(self.output_directory):
            os.makedirs(self.output_directory)
        else:
            shutil.rmtree(self.output_directory)
            os.makedirs(self.output_directory)
            
        with open(output_file_path, 'w') as f:
            for _, row in df.iterrows():
                json_record = row.to_dict()
                f.write(json.dumps(json_record) + '\n')
        
        print(f"conversion complete. JSONL file saved to {output_file_path}")
        self.seed_tasks_path = output_file_path
        shutil.copy2("seed_tasks.xlsx", os.path.join(self.output_directory, instructExperimentName + "_seed_tasks.xlsx"))
    
    def initialise_dataset(self, new_experiment: str = None, create_new_output_directory: str = None, input_data_directory: str = None):
        self.all_instructions = []
        self.all_instruction_tokens=[]
        
        if new_experiment == "Y" and create_new_output_directory == None:
            self.convert_excel_to_jsonl()
            #self.print_experiment_details()
            print('###### initialising experiment ######')
            print(self.experiment_details_text)
            self.output_write_directory = self.output_directory
        
        elif new_experiment == "Y" and create_new_output_directory == "N":
            self.convert_excel_to_jsonl()
            #self.print_experiment_details()
            print('###### initialising experiment ######')
            print(self.experiment_details_text)
            self.output_write_directory = self.output_directory
    
        elif new_experiment == "N" and create_new_output_directory == "N":
            # Prompt the user for the paths if not a fresh start
            self.output_directory = input_data_directory
            self.seed_tasks_path = os.path.join(self.output_directory, 'seed_tasks.jsonl')
            self.output_write_directory = self.output_directory

        elif new_experiment == "N" and create_new_output_directory == "Y":
            # Prompt the user for the paths if not a fresh start
            self.output_directory = input_data_directory
            self.seed_tasks_path = os.path.join(self.output_directory, 'seed_tasks.jsonl')
            self.output_write_directory = os.path.join(os.getcwd(), self.decoded_experiment_args['experiment_name'])  
            if not os.path.exists(self.output_write_directory):
                os.makedirs(self.output_write_directory)
            shutil.copy2(os.path.join(self.output_directory, 'seed_tasks.jsonl'), os.path.join(self.output_write_directory, "seed_tasks.jsonl")) 

        try:
            with open(self.seed_tasks_path, "r") as f:
                seed_tasks = [json.loads(line) for line in f]
                self.seed_instruction_data = [task["instruction"] for task in seed_tasks] 
                self.seed_output_data = [task["output"] for task in seed_tasks]
                print(f"loaded {len(self.seed_instruction_data)} human-written seed instructions and outputs")
        except FileNotFoundError:
            print(f"Error: The file at {self.seed_tasks_path} was not found.")
            return
        except json.JSONDecodeError:
            print("Error: Could not decode the JSON data in the seed tasks file.")
            return

        instruct_gen_path = os.path.join(self.output_directory, "regen.json")
        if os.path.exists(instruct_gen_path):
            try:
                with open(instruct_gen_path, 'r') as f:
                    self.machine_instruction_data = json.load(f)
                print(f"Loaded {len(self.machine_instruction_data)} machine-generated instructions")
            except json.JSONDecodeError:
                print("Error: Could not decode JSON data in regen.json.")
                return
            
        metadata_path = os.path.join(self.output_directory, "regen_with_metadata.json")
        if os.path.exists(metadata_path):
            try:
                with open(instruct_gen_path, 'r') as f:
                    self.generated_instruction_metadata = json.load(f)
                #print(f"Loaded {len(self.machine_instruction_data)} machine-generated instructions")
            except json.JSONDecodeError:
                print("Error: Could not decode JSON data in regen_with_metadata.json.")
                return
                    
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
        self.all_instructions +=  self.seed_instruction_data + self.machine_instruction_data
        self.all_instruction_tokens += [self.components['evaluator'].rouge_tokenize(inst) for inst in self.all_instructions]

    async def initial_filter_batch_response_async(self, batch_generated_metadata, batch_generated_instructions):
        processed_responses = []
        processed_metadata = []
        for batch_instructions, batch_metadata in zip(batch_generated_instructions, batch_generated_metadata):
            initial_filtered_instructions, initial_filtered_metadata = await self.components['evaluator'].initial_evaluate(batch_metadata, batch_instructions)
            
            processed_responses.append(initial_filtered_instructions)
            processed_metadata.append(initial_filtered_metadata)
        
        return processed_metadata, processed_responses

    async def post_process_batch_results(self, batch_generated_metadata, batch_generated_instructions):
        post_processed_metadata = []
        post_processed_instructions = []
        for batch_metadata, batch_instructions in zip(batch_generated_metadata, batch_generated_instructions):
            processed_metadata, processed_instructions = await self.components['evaluator'].post_process(batch_metadata, batch_instructions, self.all_instructions)
            post_processed_metadata.append(processed_metadata)
            post_processed_instructions.append(processed_instructions)
        return post_processed_metadata, post_processed_instructions

    async def append_batch_results(self, batch_generated_metadata, batch_generated_instructions):
        for batch_metadata, batch_instructions in zip(batch_generated_metadata, batch_generated_instructions):
            await self.append_results(batch_metadata, batch_instructions)
    
    async def append_results(self, batch_metadata, batch_instructions):
        id = 0
        self.all_instructions += batch_instructions
        #self.all_instruction_tokens += [scorer._tokenizer.tokenize(inst) for inst in self.all_instructions]
        self.machine_instruction_data += batch_instructions
        jdump(self.machine_instruction_data, os.path.join(self.output_write_directory, "regen.json"))
        for idx, (metadata, instructions) in enumerate(zip(batch_metadata, batch_instructions)):
            

            async def generate_single(prompt) -> str:
                return await self.components['generator'].agenerate(prompt_or_messages = prompt, system_prompt = OUTPUT_SYSTEM_PROMPT)
            #print(metadata['generated_instruction'])
            batch_metadata[idx]['idx'] = len(self.machine_instruction_data) - len(self.seed_instruction_data) + id
            id += 1
        tasks = []
        responses = []
        #split_metadata = [generated_metadata_to_append[x] for x in range(0, len(generated_metadata_to_append), 5)]
        #print(split_metadata)
        for metadata in batch_metadata:
            context_examples = random.sample(self.buffer_context_data, self.decoded_experiment_args['num_output_code_examples'])
            output_examples = ''
            for idx, instruct_output_instance in enumerate(context_examples):
                output_examples += f"EXAMPLE INSTRUCTION: {instruct_output_instance[0]}\n"
                output_examples += f"EXAMPLE OUTPUT:\n{instruct_output_instance[1]}\n"
            tasks.append(generate_single(prompt= OUTPUT_GENERATION_PROMPT.format(code_examples= output_examples, instruction= metadata['generated_instruction'])))
        responses = await asyncio.gather(*tasks)
            
        for response, metadata in zip(responses, batch_metadata):
            metadata['generated_output'] = response
        self.generated_instruction_metadata += batch_metadata
        jdump(self.generated_instruction_metadata, os.path.join(self.output_write_directory, "regen1_with_metadata.json"))
            
    async def fix_index(self):
        print("repairing indexes and post-processing outputs")
        async def generate_single(prompt: str) -> str:
                return await self.components['generator'].agenerate(prompt)
        for i, metadata in enumerate(self.generated_instruction_metadata):
            metadata['idx'] = i
            if re.search(r"## Error ## Error code: 429", metadata['generated_output']):  # Check if rate limiter error is in the response
                regenerated_response = await generate_single(
                        prompt=OUTPUT_GENERATION_PROMPT.format(instruction= self.generated_instruction_metadata[i]['generated_instruction'])
                    )
                self.generated_instruction_metadata[i]['generated_output'] = regenerated_response
        jdump(self.generated_instruction_metadata, os.path.join(self.output_write_directory, "regen_with_metadata.json"))

def _make_w_io_base(f, mode: str):
    if not isinstance(f, io.IOBase):
        f_dirname = os.path.dirname(f)
        if f_dirname != "":
            os.makedirs(f_dirname, exist_ok=True)
        f = open(f, mode=mode)
    return f


def _make_r_io_base(f, mode: str):
    if not isinstance(f, io.IOBase):
        f = open(f, mode=mode)
    return f


def jdump(obj, f, mode="w", indent=4, default=str):
    """Dump a str or dictionary to a file in json format.

    Args:
        obj: An object to be written.
        f: A string path to the location on disk.
        mode: Mode for opening the file.
        indent: Indent for storing json dictionaries.
        default: A function to handle non-serializable entries; defaults to `str`.
    """
    f = _make_w_io_base(f, mode)
    if isinstance(obj, (dict, list)):
        json.dump(obj, f, indent=indent, default=default)
    elif isinstance(obj, str):
        f.write(obj)
    else:
        raise ValueError(f"Unexpected type: {type(obj)}")
    f.close()


def jload(f, mode="r"):
    """Load a .json file into a dictionary."""
    f = _make_r_io_base(f, mode)
    jdict = json.load(f)
    f.close()
    return jdict