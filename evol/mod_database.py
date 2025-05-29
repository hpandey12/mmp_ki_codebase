# This module provides a DataBase class for managing experiment configurations, 
# reading/writing files, loading/updating instruction datasets, and performing 
# asynchronous filtering or post-processing of generated outputs.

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

# Local imports providing custom data classes, text generation, and evaluation
from mod_dataclasses import ExperimentDecodingArguments, OpenAIDecodingArguments
from mod_generator import OpenAIGenerator
from mod_evaluator import FailureDetectorEvaluator
from mod_prompts import INSTRUCT_PROMPT, OUTPUT_SYSTEM_PROMPT, OUTPUT_GENERATION_PROMPT

class DataBase:
    """
    The DataBase class loads and organizes instructions used for experiments
    involving text generation. It also manages files, directories, and
    allows asynchronous filtering/post-processing of generated results.
    """

    def __init__(
        self, 
        experiment_args: ExperimentDecodingArguments, 
        llm_args: OpenAIDecodingArguments, 
        components: Dict[str, Any]
    ):
        """
        :param experiment_args: Parsed experiment-specific arguments.
        :param llm_args: Low-level model (LLM) specific decoding arguments.
        :param components: A dictionary of references to modules like 'evaluator' or 'generator'.
        """
        # Merge the fields of ExperimentDecodingArguments and OpenAIDecodingArguments
        self.decoded_experiment_args = {
            **experiment_args.__dict__,
            **llm_args.__dict__
        }
        self.components = components
        # Strings used to store metadata about the experiment and file paths
        self.experiment_details_text = None
        self.output_directory = None
        self.output_write_directory = None
        self.seed_tasks_path = None

        # Lists storing original seed data, newly generated data, etc.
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
        """
        Converts an Excel file (xlsx) to JSONL format. Randomizes row order,
        cleans up old output directories, then outputs a seed_tasks.jsonl file.
        Also copies the original Excel file into the new directory for reference.
        """
        def convert_to_single_line(text):
            # Replace newline characters with literal '\\n'
            return text.replace('\n', '\\n')
        
        today = str(datetime.now().strftime('[%Y-%m-%d]_[%H_%M]'))
        input_file_path = self.decoded_experiment_args['xlsx_path']
        
        # Output naming
        instructExperimentName = self.decoded_experiment_args['experiment_name'] + "_" + today
        self.output_directory = os.path.join(os.getcwd(), "Trial_" + instructExperimentName)
        output_file_path = os.path.join(self.output_directory, 'seed_tasks.jsonl')
        
        # Read Excel with specified column names for instructions/outputs
        df = pandas.read_excel(input_file_path, names=['instruction', 'output'])
        
        # Convert newlines so each instruction or output becomes a single line
        df['instruction'] = df['instruction'].apply(convert_to_single_line)
        df['output'] = df['output'].apply(convert_to_single_line)
        
        # Shuffle rows
        df = df.sample(frac=1)

        # Create or recreate the output directory
        if not os.path.exists(self.output_directory):
            os.makedirs(self.output_directory)
        else:
            shutil.rmtree(self.output_directory)
            os.makedirs(self.output_directory)
            
        # Write the JSONL file
        with open(output_file_path, 'w') as f:
            for _, row in df.iterrows():
                json_record = row.to_dict()
                f.write(json.dumps(json_record) + '\n')
        
        print(f"conversion complete. JSONL file saved to {output_file_path}")
        self.seed_tasks_path = output_file_path

        # Copy the original Excel file for reference
        shutil.copy2(
            "seed_tasks.xlsx", 
            os.path.join(self.output_directory, instructExperimentName + "_seed_tasks.xlsx")
        )
    
    def initialise_dataset(
        self, 
        new_experiment: str = None, 
        create_new_output_directory: str = None, 
        input_data_directory: str = None
    ):
        """
        Prepares the dataset for the experiment. If creating a new experiment ("Y"), 
        calls convert_excel_to_jsonl(). Otherwise, loads existing seed tasks 
        and previously generated instructions (if available), 
        and sets up paths for reading/writing.

        :param new_experiment: "Y" if a new experiment is being set up, otherwise "N".
        :param create_new_output_directory: "Y" to create a new output directory, else "N".
        :param input_data_directory: If not creating a new experiment, points to existing data.
        """
        # Clear any existing instructions/tokens
        self.all_instructions = []
        self.all_instruction_tokens = []
        
        # Decide how to load data based on the user's flags
        if new_experiment == "Y" and create_new_output_directory is None:
            self.convert_excel_to_jsonl()
            print('###### initialising experiment ######')
            print(self.experiment_details_text)
            self.output_write_directory = self.output_directory
        
        elif new_experiment == "Y" and create_new_output_directory == "N":
            self.convert_excel_to_jsonl()
            print('###### initialising experiment ######')
            print(self.experiment_details_text)
            self.output_write_directory = self.output_directory
    
        elif new_experiment == "N" and create_new_output_directory == "N":
            self.output_directory = input_data_directory
            self.seed_tasks_path = os.path.join(self.output_directory, 'seed_tasks.jsonl')
            self.output_write_directory = self.output_directory

        elif new_experiment == "N" and create_new_output_directory == "Y":
            self.output_directory = input_data_directory
            self.seed_tasks_path = os.path.join(self.output_directory, 'seed_tasks.jsonl')
            self.output_write_directory = os.path.join(os.getcwd(), self.decoded_experiment_args['experiment_name'])
            if not os.path.exists(self.output_write_directory):
                os.makedirs(self.output_write_directory)
            shutil.copy2(
                os.path.join(self.output_directory, 'seed_tasks.jsonl'),
                os.path.join(self.output_write_directory, "seed_tasks.jsonl")
            )

        # Attempt to load the seed tasks (human-written instructions + outputs)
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

        # Check for existence of previously generated instructions
        instruct_gen_path = os.path.join(self.output_directory, "regen.json")
        if os.path.exists(instruct_gen_path):
            try:
                with open(instruct_gen_path, 'r') as f:
                    self.machine_instruction_data = json.load(f)
                print(f"Loaded {len(self.machine_instruction_data)} machine-generated instructions")
            except json.JSONDecodeError:
                print("Error: Could not decode JSON data in regen.json.")
                return
            
        # Check for metadata about machine-generated instructions
        metadata_path = os.path.join(self.output_directory, "regen_with_metadata.json")
        if os.path.exists(metadata_path):
            try:
                with open(instruct_gen_path, 'r') as f:
                    self.generated_instruction_metadata = json.load(f)
            except json.JSONDecodeError:
                print("Error: Could not decode JSON data in regen_with_metadata.json.")
                return

        # Prepare a scorer to create tokenized versions of instructions
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
        
        # Combine human (seed) and machine instructions into a single list
        self.all_instructions += self.seed_instruction_data + self.machine_instruction_data
        # Tokenize each for future reference in evaluator calls
        self.all_instruction_tokens += [
            self.components['evaluator'].rouge_tokenize(inst) for inst in self.all_instructions
        ]

    async def initial_filter_batch_response_async(
        self, 
        batch_generated_metadata, 
        batch_generated_instructions
    ):
        """
        Applies the evaluator's 'initial_evaluate' to filter out failing or invalid instructions,
        operating asynchronously on each batch of instructions.

        :param batch_generated_metadata: A list of metadata objects for each generated instruction batch
        :param batch_generated_instructions: A list of instruction sets corresponding to each batch
        :return: A tuple (processed_metadata, processed_responses) 
                 containing the filtered data sets.
        """
        processed_responses = []
        processed_metadata = []
        
        # For each batch, call evaluator's initial_evaluate
        for batch_instructions, batch_metadata in zip(batch_generated_instructions, batch_generated_metadata):
            initial_filtered_instructions, initial_filtered_metadata = await self.components['evaluator'].initial_evaluate(
                batch_metadata,
                batch_instructions
            )
            processed_responses.append(initial_filtered_instructions)
            processed_metadata.append(initial_filtered_metadata)
        
        return processed_metadata, processed_responses

    async def post_process_batch_results(self, batch_generated_metadata, batch_generated_instructions):
        """
        For each batch, calls evaluator's 'post_process' method to compute or update 
        metrics (like average ROUGE). The method returns the updated metadata and instructions.

        :param batch_generated_metadata: A list of metadata objects for each batch
        :param batch_generated_instructions: A list of instruction sets
        :return: (post_processed_metadata, post_processed_instructions)
                 storing the results after applying post-processing logic.
        """
        post_processed_metadata = []
        post_processed_instructions = []
        for batch_metadata, batch_instructions in zip(batch_generated_metadata, batch_generated_instructions):
            processed_metadata, processed_instructions = await self.components['evaluator'].post_process(
                batch_metadata, 
                batch_instructions, 
                self.all_instructions
            )
            post_processed_metadata.append(processed_metadata)
            post_processed_instructions.append(processed_instructions)
        
        return post_processed_metadata, post_processed_instructions

    async def append_batch_results(self, batch_generated_metadata, batch_generated_instructions):
        """
        Helper method to sequentially call 'append_results' for each batch of 
        metadata and instructions. This updates the internal lists and saves 
        any new machine-generated instructions to disk.
        """
        for batch_metadata, batch_instructions in zip(batch_generated_metadata, batch_generated_instructions):
            await self.append_results(batch_metadata, batch_instructions)
    
    async def append_results(self, batch_metadata, batch_instructions):
        """
        Appends newly generated instructions to the database, writes them to 'regen.json',
        requests possible output expansions from the model, and updates metadata.

        :param batch_metadata: Metadata records associated with the new instructions
        :param batch_instructions: The newly generated instructions themselves
        """
        id = 0
        # Integrate new instructions into the total sets
        self.all_instructions += batch_instructions
        self.machine_instruction_data += batch_instructions
        
        # Save the updated machine data
        jdump(self.machine_instruction_data, os.path.join(self.output_write_directory, "regen.json"))

        # Update each metadata item with an index
        for idx, (metadata, instructions) in enumerate(zip(batch_metadata, batch_instructions)):
            async def generate_single(prompt) -> str:
                return await self.components['generator'].agenerate(
                    prompt_or_messages=prompt, 
                    system_prompt=OUTPUT_SYSTEM_PROMPT
                )
            # Mark the index as offset from the existing instructions
            metadata['idx'] = len(self.machine_instruction_data) - len(self.seed_instruction_data) + id
            id += 1

        # For each metadata entry, generate additional output 
        # 'OUTPUT_GENERATION_PROMPT' might incorporate example outputs
        tasks = []
        for metadata in batch_metadata:
            context_examples = random.sample(
                self.buffer_context_data, 
                self.decoded_experiment_args['num_output_code_examples']
            )
            output_examples = ''
            # Accumulate 'EXAMPLE INSTRUCTION' / 'EXAMPLE OUTPUT' pairs
            for idx, instruct_output_instance in enumerate(context_examples):
                output_examples += f"EXAMPLE INSTRUCTION: {instruct_output_instance[0]}\n"
                output_examples += f"EXAMPLE OUTPUT:\n{instruct_output_instance[1]}\n"
            
            tasks.append(generate_single(
                prompt=OUTPUT_GENERATION_PROMPT.format(
                    code_examples=output_examples, 
                    instruction=metadata['generated_instruction']
                )
            ))
        
        responses = await asyncio.gather(*tasks)
        
        # Assign the newly generated output to the metadata
        for response, metadata in zip(responses, batch_metadata):
            metadata['generated_output'] = response
        
        # Extend the overall metadata list with the new records
        self.generated_instruction_metadata += batch_metadata
        jdump(
            self.generated_instruction_metadata, 
            os.path.join(self.output_write_directory, "regen1_with_metadata.json")
        )
            
    async def fix_index(self):
        """
        Attempts to fix any issues with the indexing of instructions
        or correct outputs if they contain rate-limiter errors. 
        Rewrites the revised data to 'regen_with_metadata.json'.
        """
        print("repairing indexes and post-processing outputs")
        
        async def generate_single(prompt: str) -> str:
            return await self.components['generator'].agenerate(prompt)
        
        for i, metadata in enumerate(self.generated_instruction_metadata):
            metadata['idx'] = i
            # If we detect an error (like a 429 rate limit), re-generate output
            if re.search(r"## Error ## Error code: 429", metadata['generated_output']):
                regenerated_response = await generate_single(
                    prompt=OUTPUT_GENERATION_PROMPT.format(
                        instruction=self.generated_instruction_metadata[i]['generated_instruction']
                    )
                )
                self.generated_instruction_metadata[i]['generated_output'] = regenerated_response
        
        jdump(
            self.generated_instruction_metadata, 
            os.path.join(self.output_write_directory, "regen_with_metadata.json")
        )

def _make_w_io_base(f, mode: str):
    """
    Utility function to ensure an IOBase object is open for writing.
    If 'f' is a path (str), it creates directories if necessary and opens the file.
    """
    if not isinstance(f, io.IOBase):
        f_dirname = os.path.dirname(f)
        if f_dirname != "":
            os.makedirs(f_dirname, exist_ok=True)
        f = open(f, mode=mode)
    return f

def _make_r_io_base(f, mode: str):
    """
    Utility function to ensure an IOBase object is open for reading.
    If 'f' is a path (str), it opens that file for reading.
    """
    if not isinstance(f, io.IOBase):
        f = open(f, mode=mode)
    return f

def jdump(obj, f, mode="w", indent=4, default=str):
    """
    Write an object as JSON to a file (or file-like object). If 'obj' is a dictionary or list,
    it is written in JSON format. If it's a string, it's directly written to the file.

    :param obj: The object or string to store.
    :param f: File path or IOBase object for writing.
    :param mode: The write mode, typically 'w'.
    :param indent: Indentation level for JSON output.
    :param default: A function that gets called for objects that cannot 
                    be serialized, defaulting to 'str'.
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
    """
    Load a JSON file (or file-like object) into a Python dictionary or list.
    :param f: File path or IOBase object for reading.
    :param mode: The file open mode, typically 'r'.
    :return: The loaded JSON data as a Python object.
    """
    f = _make_r_io_base(f, mode)
    jdict = json.load(f)
    f.close()
    return jdict