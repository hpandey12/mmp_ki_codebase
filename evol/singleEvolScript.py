from tqdm import tqdm
import time
import asyncio
import argparse
from pathlib import Path

from mod_generator import OpenAIGenerator
from mod_evolver import Evolver
from mod_evaluator import FailureDetectorEvaluator
from mod_dataclasses import OpenAIDecodingArguments, ExperimentDecodingArguments
from mod_database import DataBase

from mod_evol import Evol

async def main(create_new_experiment, create_new_output_directory, experiment_name, input_data_directory):
    #initialise experiment
    #create database for generated and seed task data
    #experiment_name = 'evolGenerate1.2'
    xlsx_path = 'seed_tasks.xlsx'

    ### RELATED TO INSTRUCTION GENERATION #####
    num_instructions_to_generate = 530#1050 #total number of instructions to generate
    num_prompt_instructions = 6 #total number of in-context examples
    num_machine_generated_prompts = 3 #number of machine generated prompts included in the in-context examples
    request_batch_size = 3 #number of batches per self-instruct call
    request_batch_response = 5 #number of self-instruct instructions to generate per batch
    num_fusions = 3*request_batch_size #number of instructions to generate through fusion per batch

    num_cpus = 8 #for multiprocessing in evol and instruct operations

    experiment_args = ExperimentDecodingArguments(
        experiment_name = experiment_name,
        xlsx_path = xlsx_path,
        num_instructions_to_generate = num_instructions_to_generate,
        num_prompt_instructions = num_prompt_instructions,
        num_machine_generated_prompts = num_machine_generated_prompts,
        request_batch_size = request_batch_size,
        request_batch_response = request_batch_response,
        num_cpus = num_cpus,
        )

    api_key = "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"

    ### RELATED TO THE GENERATORS ###
    model ='gpt-4o-mini'
    temperature = 0.9 #this is for the self-instruct
    n = 1 # the number of chat completion choices to generate for each input message
    max_completion_tokens = 4096  # hard-code to maximize the length. the requests will be automatically adjusted
    top_p = 0.5 #also for the self instruct

    ## initialise generator
    generator_decoding_args = OpenAIDecodingArguments(
                model = model,
                temperature = temperature,
                n = n, # the number of chat completion choices to generate for each input message
                max_completion_tokens = max_completion_tokens,  # hard-code to maximize the length. the requests will be automatically adjusted
                top_p = top_p,
            )
    generator = OpenAIGenerator(api_key= api_key, decoding_args= generator_decoding_args)

    ## initialise evolver
    evolver_decoding_args = OpenAIDecodingArguments(
                model = model,
                temperature = 0.8,
                n = 1, # the number of chat completion choices to generate for each input message
                max_completion_tokens = max_completion_tokens,  # hard-code to maximize the length. the requests will be automatically adjusted
                top_p = 0.75,
            )
    evolver_generator = OpenAIGenerator(api_key= api_key, decoding_args= evolver_decoding_args)
    evolver = Evolver(generator = evolver_generator)

    ## initiliase evaluator
    evaluator_decoding_args = OpenAIDecodingArguments(
                model = model,
                temperature = 0.0,
                n = 1, # the number of chat completion choices to generate for each input message
                max_completion_tokens = max_completion_tokens,  # hard-code to maximize the length. the requests will be automatically adjusted
                top_p = 0.25,
            )
    evaluator_generator = OpenAIGenerator(api_key= api_key, decoding_args= evaluator_decoding_args)
    evaluator = FailureDetectorEvaluator(generator= evaluator_generator, max_workers= num_cpus)

    #initialise evol instruct
    evol_components = {
            'generator': generator,
            'evolver': evolver,
            'evaluator': evaluator,
        }   
    evol = Evol(evol_components)

    ## create database, create experiment files, and initialise
    database = DataBase(experiment_args=experiment_args, llm_args = generator_decoding_args, components= {'generator': generator})

    database.initialise_dataset(new_experiment= create_new_experiment,
                                create_new_output_directory= create_new_output_directory,
                                input_data_directory= input_data_directory) #fresh start as in create a new experiment  
    # "N" means using existing directory where you then have to enter the output directory and location of the seed tasks jsonl in the pop-ups

    request_idx = 0
    total_start_time = time.time()
    try:
        while len(database.machine_instruction_data) < num_instructions_to_generate:
            with tqdm(total=num_instructions_to_generate, desc="generating instructions", position=0, leave=True) as pbar:
                request_start = time.time()
                # Initial batch preparation
                request_idx += 1
                batch_instructions = evol.initialise_batch(database= database)
                #print("evol - batch initialisation complete")

                # Evolve the responses
                #print("\nevol - batch instruction evolution initiating")
                evol_request_start = time.time()
                evol_evolution_metadata, evolution_responses = await evol.evolve_batch_async(
                    instruction_list= batch_instructions,
                    evol_epochs= 1,
                    evol_type= 'DEPTH'
                    )
                
                evol_fusion_metadata, fusion_responses = await evol.evolve_fusion_async(
                    instruction_list= database.seed_instruction_data + evolution_responses,
                    num_fusions= num_fusions
                    )
                evol_request_duration = time.time() - evol_request_start
                
                # Evaluate evolved instructions
                evol_process_start = time.time()
                evol_general_responses = evolution_responses + fusion_responses
                evol_general_metadata = evol_evolution_metadata + evol_fusion_metadata
                
                evolution_metadata, processed_evolution_results = await evol.post_process_batch_response_async(
                                    original_instruction_data= database,
                                    evolved_instructions= evol_general_responses,
                                    evol_metadata_history = evol_general_metadata,
                                    eval_type= 'rouge'
                                )

                evol_process_duration = time.time() - evol_process_start
                print(f"evolution generation request {request_idx} took {evol_request_duration:.2f}s, processing took {evol_process_duration:.2f}s")
                
                writing_process_start = time.time()
                await database.append_results(evol_instructions= processed_evolution_results,
                                evol_metadata= evolution_metadata,
                                accept_percentage= 1.0
                                )
                
                end_results = len(processed_evolution_results)
                writing_process_duration = time.time() - writing_process_start
                print(f"output writing request {request_idx} took {writing_process_duration:.2f}s")
                print(f"generated {len(evol_general_responses)} instructions, kept {end_results} instructions")
                request_duration  = time.time() - request_start
                print(f"\n-----------------------------------------------------------")
                print(f"---------generation request {request_idx} took {request_duration:.2f}s---------")
                print(f"TOTAL INSTRUCTION-OUTPUT INSTANCES GENERATED: {len(database.machine_instruction_data)}")
                print(f"-----------------------------------------------------------\n")
                pbar.update(len(database.machine_instruction_data))
                

    except asyncio.CancelledError:
        print("Loop was cancelled.")
    finally:
        total_duration = time.time() - total_start_time
        print(f"generation took {total_duration:.2f}s")

if __name__ == "__main__":
    import asyncio
    # Set up argument parsing
    parser = argparse.ArgumentParser(description="Set up an experiment with optional configurations.")
    
    parser.add_argument("--create_new_experiment", type= str, choices= ["Y", "N"], required= True, help= "Specify whether to create a new experiment (Y/N).")
    parser.add_argument("--create_new_output_directory", type= str, choices= ["Y", "N"], required= False, help= "Specify whether to create a new output directory (Y/N).")
    parser.add_argument("--experiment_name", type= str, required= True, help= "The name of the experiment.")
    parser.add_argument("--input_data_directory", type= Path, required= True, help= "Path to the input data directory.")
    
    # Parse the command-line arguments
    args = parser.parse_args()

    # Run the asynchronous main function with the parsed arguments
    asyncio.run(
        main(
            create_new_experiment=args.create_new_experiment,
            create_new_output_directory=args.create_new_output_directory,
            experiment_name=args.experiment_name,
            input_data_directory=args.input_data_directory
        )
    )