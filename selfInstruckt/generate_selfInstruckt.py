import time
import asyncio
from tqdm import tqdm

# Import everything needed from the config
from config_experiment import (
    instruckt,
    database,
    num_instructions_to_generate
)
async def main():
    request_idx = 0
    total_start_time = time.time()
    try:
        # Loop until we've generated the desired number of instructions
        while len(database.machine_instruction_data) < num_instructions_to_generate:
            with tqdm(total=num_instructions_to_generate,
                      desc="generating instructions",
                      position=0,
                      leave=True) as pbar:
                
                request_start = time.time()
                request_idx += 1

                # 1. Initialize batch
                instruct_request_start = time.time()
                batch = instruckt.initialise_batch(database=database, modify_prompt=False)

                # 2. Generate instructions asynchronously
                metadata, results = await instruckt.generate_response_async(batch)
                instruct_request_duration = time.time() - instruct_request_start

                # 3. Post-process responses
                process_start = time.time()
                instruct_metadata, processed_instruct_responses = await database.initial_filter_batch_response_async(
                    metadata,
                    results
                )
                post_processed_metadata, post_processed_instructions = \
                    await database.post_process_batch_results(instruct_metadata, processed_instruct_responses)
                process_duration = time.time() - process_start

                print(f"self-instruct instruction generation request {request_idx} "
                      f"took {instruct_request_duration:.2f}s, processing took {process_duration:.2f}s")

                # 4. Write results to the database
                writing_process_start = time.time()
                await database.append_batch_results(
                    post_processed_metadata,
                    post_processed_instructions
                )
                end_results = len(processed_instruct_responses)
                writing_process_duration = time.time() - writing_process_start

                print(f"output writing request {request_idx} took {writing_process_duration:.2f}s")
                print(f"generated {len(results)} instructions, kept {end_results} instructions")

                # Logging
                request_duration = time.time() - request_start
                print("\n-----------------------------------------------------------")
                print(f"---------generation request {request_idx} took {request_duration:.2f}s---------")
                print(f"TOTAL INSTRUCTION-OUTPUT INSTANCES GENERATED: {len(database.machine_instruction_data)}")
                print("-----------------------------------------------------------\n")
                pbar.update(len(database.machine_instruction_data))

    except asyncio.CancelledError:
        print("Loop was cancelled.")

    finally:
        # Final cleanup
        fix_start = time.time()
        await database.fix_index()
        fix_duration = time.time() - fix_start
        print(f"final post-processing took {fix_duration:.2f}s")

        total_duration = time.time() - total_start_time
        print(f"generation took {total_duration:.2f}s")

# Standard entry point for async code
if __name__ == "__main__":
    asyncio.run(main())