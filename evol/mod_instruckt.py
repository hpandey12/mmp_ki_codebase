# This module defines a class that orchestrates the creation of instruction prompts
# and then invokes an asynchronous generation process to produce multiple instructions.

import random
import re
import asyncio
from typing import List, Any, Dict, Tuple

# Local module imports providing functionality for:
# - text generation (OpenAIGenerator)
# - failure detection evaluation (FailureDetectorEvaluator)
# - database access (DataBase)
# - system prompts and instruction prompt templates
from mod_generator import OpenAIGenerator
from mod_evaluator import FailureDetectorEvaluator
from mod_database import DataBase
from mod_prompts import (
    INST_SYS_PROMPT,
    INSTRUCT_SYSTEM_PROMPT0,
    INSTRUCT_PROMPT,
    INSTRUCT_PROMPT2,
    INSTRUCT_SYSTEM_PROMPT,
    INSTRUCT_PROMPT0
)

class Instruckt:
    """
    The 'Instruckt' class handles:
    1) building prompt batches for generating instructions,
    2) actually calling the generator asynchronously to produce results,
    3) parsing returned instructions out of the generator outputs.
    """

    def __init__(self, components: Dict[str, Any]):
        """
        Initialize with a dictionary of components that may include:
        - 'generator': a BaseGenerator or OpenAIGenerator instance,
        - optionally other components like 'evaluator'.
        
        'generated_instructions' and 'generated_instruction_tokens' track
        any produced instructions or their tokens.
        """
        self.components = components
        self.generated_instructions = []
        self.generated_instruction_tokens = []
        
    def initialise_batch(self, database: DataBase, modify_prompt=False) -> List[Any]:
        """
        Prepare a batch of prompts, combining:
        - randomly sampled machine instructions
        - randomly sampled human-written instructions/examples
        
        The last element of the returned list is the system prompt, which
        controls the "personality"/behavior of the AI.
        
        :param database: Provides machine/human instruction data and 
                         argument settings for how many examples to sample.
        :param modify_prompt: If True, uses an alternative method to structure
                              the user and assistant messages. Otherwise,
                              a straightforward single 'user' message is created.
        :return: A list of 'batch_inputs', where 
                 each element is a list of role-content dictionaries. 
                 The final appended item is the system prompt string.
        """
        def format_in_context_examples(prompt_example_instructions):
            """
            Format a list of instructions as numbered lines for a single text prompt.
            Whitespace is trimmed, and trailing colons are removed.
            """
            temp_content = ''
            for idx, context_example in enumerate(prompt_example_instructions):
                # Replace multiple spaces with one, strip, remove trailing colon
                context_example = re.sub(r"\s+", " ", context_example).strip().rstrip(":")
                temp_content += f"{idx+1}. {context_example}\n"
            return temp_content

        # Clear any existing context data in the database,
        # then prepare new placeholders for the new batch
        database.buffer_context_data = []
        batch_inputs = []
        buffer_examples = []

        # We'll create as many prompt sets as 'request_batch_size' indicates
        for _ in range(database.decoded_experiment_args['request_batch_size']):
            # 1. Randomly sample from machine_instruction_data
            machine_prompt_examples = random.sample(
                database.machine_instruction_data,
                min(
                    int(database.decoded_experiment_args['num_machine_prompt_examples']),
                    len(database.machine_instruction_data)
                )
            )
            # 2. Randomly sample from the "human" instructions/outputs
            human_examples_zip = list(zip(database.seed_instruction_data, database.seed_output_data))
            human_prompt_random_samples = random.sample(
                human_examples_zip,
                min(
                    int(database.decoded_experiment_args['num_human_prompt_examples']),
                    len(database.seed_instruction_data)
                )
            )
            human_prompt_examples, human_code_examples = zip(*human_prompt_random_samples)
            human_prompt_examples = list(human_prompt_examples)
            # Keep track of code examples for possible future use
            buffer_examples += list(human_code_examples)
               
            # The default system prompt for instruction generation
            system_prompt = INST_SYS_PROMPT
            
            # If the user doesn't want to modify the prompt structure,
            # we create a single 'user' message containing all examples
            if not modify_prompt:
                # Combine machine and human examples
                prompt_example_instructions = machine_prompt_examples + human_prompt_examples
                random.shuffle(prompt_example_instructions)
                
                prompt_under_construction = INSTRUCT_PROMPT
                # Convert all examples to a formatted string
                examples = format_in_context_examples(prompt_example_instructions)
                
                # Insert them into the prompt template
                prompt_under_construction = prompt_under_construction.format(
                    in_context_examples=examples,
                    num_generations=database.decoded_experiment_args['request_batch_response']
                )
                # Create a single user message containing the entire prompt
                prompt = [{"role": "user", "content": prompt_under_construction}]
            
            else:
                # If modifying the prompt structure, we break out the examples
                # into a series of user/assistant messages
                def format_message(examples):
                    # Start with a 'user' message indicating how many examples
                    prompt_under_construction = [{
                        "role": "user", 
                        "content": INSTRUCT_PROMPT2.format(num_generations=len(examples))
                    }]
                    # Then respond with an 'assistant' message listing examples
                    prompt_under_construction += [{
                        "role": "assistant", 
                        "content": format_in_context_examples(examples)
                    }]
                    return prompt_under_construction
                
                prompt = []
                machine_example_prompt = []
                human_example_prompt = []

                # For machine examples
                if machine_prompt_examples:
                    machine_example_prompt = format_message(machine_prompt_examples)
                # For human examples
                if human_prompt_examples:
                    human_example_prompt = format_message(human_prompt_examples)
                
                # Combine the two sets of conversation-like messages
                prompt = machine_example_prompt + human_example_prompt
                # Finally add one more user message requesting the final instructions
                prompt += [{
                    "role": "user", 
                    "content": INSTRUCT_PROMPT2.format(num_generations=database.decoded_experiment_args['request_batch_response'])
                }]
            
            # Collect the built prompt for this iteration
            batch_inputs.append(prompt)

        # After building all prompt sets, place the system prompt as the last element
        batch_inputs.append(system_prompt)
        # Store the code examples in the buffer_context_data field
        database.buffer_context_data = buffer_examples

        return batch_inputs
        
    async def generate_response_async(self, batch_inputs: List[str]):
        """
        Asynchronously processes a list of prompt 'batches'. Each batch in 
        'batch_inputs' is a list of {role, content} messages for the generator.
        
        The last item in 'batch_inputs' is assumed to be the system_prompt, 
        which is popped off before generation. Then:
          - We simultaneously call 'generate_single' on all prompts in 'batch_inputs'.
          - We parse each response to extract numbered lines representing instructions.
          - We build and return both an evolution 'history' and the final 'results'.
        
        :param batch_inputs: A list of lists of role-content messages (some prompts). 
                            The final element is the system prompt string.
        :return: (batch_history, batch_results), where:
                 batch_history = metadata of how each prompt was generated
                 batch_results = the final text instructions produced for each batch
        """
        # Internal helper that calls the configured generator asynchronously
        async def generate_single(messages: List[Dict[str, str]], system_prompt: str) -> str:
            return await self.components['generator'].agenerate(
                prompt_or_messages=messages,
                system_prompt=system_prompt
            )
        
        # The last item in batch_inputs is the system prompt. Pop it out.
        system_prompt = batch_inputs.pop(-1)
        
        # Create tasks to generate responses for each batch, concurrently
        tasks = [generate_single(prompt, system_prompt) for prompt in batch_inputs]
        responses = await asyncio.gather(*tasks)
        
        # Each response is a single string that may contain multiple numbered lines
        results = []
        for response in responses:
            lines = response.splitlines()
            # Extract lines that start with a digit (like "1. something")
            # We store them in 'result'.
            result = [line for line in lines if re.match(r'^\d+', line)]
            # Then strip off the numbering, leaving just the text
            result = [re.split(r'^\d+\.', result_line)[-1].strip() for result_line in result]
            # Accumulate these text segments from every response
            results.extend(result)
        
        # Build metadata for each generated instruction. 
        # 'temp_history' is a list of dictionaries, 
        # each with a 'generated_instruction'.
        temp_history = []
        for result in results:
            temp_history.append({
                'generated_instruction': result,
                'generation_type': 'self-instruct',
                'seed_instruction': []  # This can store prompts used generation
            })
        
        batch_results = []
        batch_history = []
        # We then partition the 'results' list back among the original batches
        for i in range(len(batch_inputs)):
            # Divvy up the results equally for each batch
            batch = results[i * len(results)//len(batch_inputs) : (i+1)*len(results)//len(batch_inputs)]
            # Store the original prompt messages in each item of temp_history
            for idx in range(i * len(results)//len(batch_inputs), (i+1)*len(results)//len(batch_inputs)):
                temp_history[idx]['seed_instruction'] = batch_inputs[i]
            
            # For each batch, store a slice of temp_history 
            batch_history.append(
                temp_history[i * len(results)//len(batch_inputs) : (i+1)*len(results)//len(batch_inputs)]
            )
            batch_results.append(batch)
        
        return batch_history, batch_results