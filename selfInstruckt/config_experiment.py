from mod_generator import OpenAIGenerator
from mod_evaluator import FailureDetectorEvaluator
from mod_dataclasses import OpenAIDecodingArguments, ExperimentDecodingArguments
from mod_database import DataBase
from mod_instruckt import Instruckt

###################################################################################
# EXPERIMENT CONFIGURATION 
###################################################################################

experiment_name = 'playtest'
xlsx_path = 'nl_seed_tasks.xlsx'

# Instruction generation arguments
num_instructions_to_generate = 20    # total number of instructions to generate

## in-context examples for instruction generation prompt
num_human_prompt_examples = 4    # total number of in-context examples
num_machine_prompt_examples = 3    # number of machine-generated prompts included

## in-context examples for outcode generation prompt
num_output_code_examples = 3        


request_batch_size = 3    # number of batches per instruction-instance call

## number of instruction-output instances generated per batch
request_batch_response = 5    # number of self-instruct instructions to generate per batch

num_cpus = 8    # for multiprocessing in evol and instruct operations


###################################################################################
# INITIALISE EXPERIMENT
###################################################################################
experiment_args = ExperimentDecodingArguments(
    experiment_name=experiment_name,
    xlsx_path=xlsx_path,
    num_instructions_to_generate=num_instructions_to_generate,
    num_human_prompt_examples=num_human_prompt_examples,
    num_machine_prompt_examples=num_machine_prompt_examples,
    num_output_code_examples=num_output_code_examples,
    request_batch_size=request_batch_size,
    request_batch_response=request_batch_response,
    num_cpus=num_cpus,
)

api_key = ""

###################################################################################
# LLM GENERATOR AND EVALUATOR ARGUMENTS AND INITIALISATION
###################################################################################
model = 'gpt-4.1-mini'
temperature = 0.9  # for self-instruct
n = 1              # number of chat completion choices
max_completion_tokens = 4096
top_p = 0.5        # also for self-instruct

# Generator decoding arguments
generator_decoding_args = OpenAIDecodingArguments(
    model=model,
    temperature=temperature,
    n=n,
    max_completion_tokens=max_completion_tokens,
    top_p=top_p,
)


# Evaluator decoding arguments
evaluator_decoding_args = OpenAIDecodingArguments(
    model=model,
    temperature=0.0,
    n=1,
    max_completion_tokens=max_completion_tokens,
    top_p=0.25,
)

generator = OpenAIGenerator(
    api_key=api_key,
    decoding_args=generator_decoding_args
)

evaluator_generator = OpenAIGenerator(
    api_key=api_key,
    decoding_args=evaluator_decoding_args
)

evaluator = FailureDetectorEvaluator(
    generator=evaluator_generator,
    max_workers=num_cpus
)

###################################################################################
# INITIALISE INSTRUCT COMPONENTS 
###################################################################################
instruct_components = {
    'generator': generator,
    'evaluator': evaluator
}

instruckt = Instruckt(instruct_components)

###################################################################################
# INITIALISE DATABASE AND CHOOSE TO CREATE NEW EXPERIMENT
###################################################################################
# Create and initialize database
database = DataBase(
    experiment_args=experiment_args,
    llm_args=generator_decoding_args,
    components={'generator': generator, 'evaluator': evaluator}
)

database.initialise_dataset(new_experiment="Y")