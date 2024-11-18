# README: sim-evol-data-generation-framework

## Overview
This project implements a framework for generating, evolving, and evaluating task instructions using a combination of large language models (LLMs) and custom pipelines. It automates the process of creating high-quality instructions by leveraging self-instruct, evolutionary algorithms, and robust evaluation mechanisms.

## Key Components
The framework is built using several modules:

1. **Generator**: Creates instructions based on input prompts and configurations.
2. **Evolver**: Iteratively refines instructions using evolutionary principles.
3. **Evaluator**: Assesses instructions to ensure quality and relevance.
4. **Database**: Manages experimental data, including instructions and metadata.
5. **Self-Instruct**: Combines the generator and evaluator to iteratively improve instructions.
6. **Evol-Instruct**: Integrates the generator, evolver, and evaluator to evolve instructions further.

## Setup
### Prerequisites
- Python 3.8 or later
- Install dependencies: `tqdm`, `argparse`, and others in the `mod_*` files.

### Configuration
Key parameters are defined at the beginning of the script:

- **Experiment Settings**:
  - `experiment_name`: Name of the experiment.
  - `xlsx_path`: Path to the seed tasks Excel file.
  - `num_instructions_to_generate`: Total instructions to generate.
  - `num_prompt_instructions`: Number of in-context examples.
  - `num_machine_generated_prompts`: Number of AI-generated prompts in examples.
  - `request_batch_size`: Number of batches per self-instruct call.
  - `request_batch_response`: Instructions per batch.
  - `num_cpus`: Number of CPUs for multiprocessing.

- **LLM Settings**:
  - `model`: Name of the LLM.
  - `temperature`, `top_p`: Decoding parameters for sampling.
  - `n`: Number of responses per input.
  - `max_completion_tokens`: Maximum tokens for generated content.

- **API Key**: Replace `api_key` with your OpenAI key.

## Code Structure
1. **Initialization**:
   - Experiment configurations are stored in `ExperimentDecodingArguments`.
   - `OpenAIGenerator` instances are created for the generator, evolver, and evaluator, with tailored decoding arguments.

2. **Pipeline Components**:
   - `Instruckt`: Implements the self-instruct process by combining generation and evaluation.
   - `Evol`: Adds an evolutionary layer to instruction generation.

3. **Database**:
   - Initialized via `DataBase` to store and manage results.
   - Set `new_experiment` to `"Y"` for a new experiment, or `"N"` to resume.

4. **Main Loop**:
   - Asynchronously generates, evolves, and evaluates instructions.
   - Each iteration:
     - Generates instructions.
     - Evolves generated instructions using evolutionary strategies.
     - Evaluates results for relevance and quality.
     - Appends processed results to the database.

5. **Progress Tracking**:
   - Uses `tqdm` to display progress of instruction generation.

## Usage
1. Configure the experiment and LLM settings at the top of the script.
2. Ensure the seed tasks file (`seed_tasks.xlsx`) exists at the specified path.
3. Run the script:
   ```bash
   python script_name.py
   ```
4. Monitor progress via the command-line output and `tqdm` progress bar.

### Example Workflow
1. **Initialization**:
   - Create a new database with seed tasks from `seed_tasks.xlsx`.

2. **Instruction Generation**:
   - The generator creates task instructions in batches.
   - Responses are processed and added to the database.

3. **Instruction Evolution**:
   - Generated instructions are refined through evolutionary methods (`BREADTH` strategy with 2 epochs).

4. **Evaluation**:
   - All instructions are evaluated using similarity metrics (e.g., `rouge`).

5. **Results**:
   - Instructions and metadata are saved to the database.

## Key Functions
### `instruckt.initialise_batch(database)`
Prepares an initial batch of instructions for self-instruction.

### `instruckt.generate_batch_response_async(batch)`
Asynchronously generates responses for the current batch.

### `instruckt.post_process_batch_response_async(responses, instruction_database)`
Processes generated responses and integrates them into the database.

### `evol.evolve_batch_async(instruction_list, evol_epochs, evol_type)`
Evolves a batch of instructions using the specified evolutionary strategy.

### `evol.evaluate_batch_async(original_instruction_data, evolved_instructions, eval_type)`
Evaluates evolved instructions for quality and relevance.

### `database.append_results(...)`
Stores instructions, metadata, and evaluation results in the database.

## Customization
To adjust the framework for specific requirements:

- **LLM Model**: Change the `model` and associated decoding parameters.
- **Evolution Strategy**: Modify `evol_type` and `evol_epochs` to test different strategies.
- **Evaluation Metrics**: Update `eval_type` in `evol.evaluate_batch_async`.

## Modules
1. ### ### `mod_database`
This module handles data management and processing for machine-generated and human-generated instructions. It facilitates dataset initialization, experiment management, data storage, and metadata handling.

#### Key Classes and Functions:
1. **`ExperimentDecodingArguments` and `OpenAIDecodingArguments` (Dataclasses)**  
   - **Purpose**: Store experiment and decoding parameters such as model name, temperature, batch size, and the number of instructions to generate.
   - **Usage**: Passed to the `DataBase` class for configuration.

2. **`DataBase` (Class)**  
   - **Purpose**: Manages experiment-related data such as instructions, metadata, and dataset initialization.

   **Key Methods**:
   - `convert_excel_to_jsonl`: Converts seed instructions from Excel to JSONL format, prepares an output directory, and shuffles data.
   - `initialise_dataset`: Initializes the dataset by loading seed and machine-generated instructions, and prepares for data processing.
   - `print_experiment_details`: Prints formatted experiment details based on configuration.
   - `append_results`: Appends new instructions and their metadata to the dataset while ensuring randomness and sampling based on the acceptance percentage.

3. **Helper Functions**:
   - `_make_w_io_base` and `_make_r_io_base`: Handle file I/O operations, ensuring directories exist or opening files in specified modes.
   - `jdump`: Writes data to a JSON file, supporting both string and dictionary inputs.
   - `jload`: Loads JSON files into Python dictionaries.

2. ### `mod_generator` 
This module provides functionality for interfacing with OpenAI's API to generate text completions synchronously and asynchronously.

#### Key Classes and Functions:
1. **`BaseGenerator` (Abstract Base Class)**  
   - **Purpose**: Defines a common interface for text generation.  
   - **Methods**:  
     - `generate(prompt, system_prompt, temperature)`: Abstract method for synchronous generation.  
     - `agenerate(prompt, system_prompt, temperature)`: Abstract method for asynchronous generation.

2. **`OpenAIGenerator` (Class)**  
   - **Purpose**: Implements the `BaseGenerator` interface, integrating with OpenAI's API.  
   - **Constructor**:  
     - `__init__(api_key, decoding_args)`: Initializes the client for API calls using the provided API key and decoding arguments.  

   **Key Methods**:  
   - `generate(prompt, system_prompt)`:  
     - Performs a synchronous call to OpenAI's chat API, using the prompt and system prompt.  
     - Returns the generated text completion.  
   - `agenerate(prompt, system_prompt)`:  
     - Performs an asynchronous call to OpenAI's chat API, using the prompt and system prompt.  
     - Returns the generated text completion or "error" if the call fails.  

This module facilitates both blocking and non-blocking interactions with the OpenAI API for generating responses.


3. ### `mod_evolver`
This module provides an interface and implementation for generating evolved instructions using predefined mutation methods or user-defined prompts.

#### Key Classes and Functions:
1. **`BaseEvolver` (Abstract Base Class)**  
   - Defines the interface for an evolver.  
   - Abstract Methods:  
     - **`evolve(instruction: str, evolving_method: str)`**: Must implement a method to evolve a given instruction using a specified method.

2. **`Evolver` (Class)**  
   - **Purpose**: Implements the evolution of instructions using random or specified mutation methods, supported by a text generation model.

   **Key Methods**:
   - **`__init__(generator: BaseGenerator)`**:  
     - Initializes the `Evolver` with a generator capable of creating evolved outputs.

   - **`evolution_instruction_generation(instruction: str, evolving_method: str = None) -> Tuple[str, str]`**:  
     - Generates an evolution prompt based on the provided instruction.  
     - If `evolving_method` is `None`, a random mutation method is selected from `Mutation`.  
     - Returns:  
       - The mutation method name.  
       - The formatted evolution prompt.

   - **`evolve_async(instruction: str = None, evolving_method: str = None) -> str`**:  
     - Asynchronously generates an evolved instruction based on the provided instruction and method.  
     - If `evolving_method` is not provided, it defaults to a randomly chosen method.

   - **`evolve(instruction: str, evolving_method: str = None, n: int = 1) -> List[str]`**:  
     - Synchronously evolves a given instruction by invoking the asynchronous method.  
     - Returns a list of evolved instructions.

4. ### `mod_evaluator`
This module defines an evaluator for detecting and evaluating failures in generated responses using rule-based patterns, ROUGE metrics, and LLM-based scoring.

#### Key Classes and Functions:
1. **`BaseEvaluator` (Abstract Base Class)**  
   - Defines the interface for evaluators.  
   - Abstract Methods:  
     - **`initial_evaluate(responses: List[str]) -> List[bool]`**: Must return a list indicating whether each response fails initial evaluation.  
     - **`evaluate(instructions: List[str], responses: List[str], eval_type: str)`**: Must return evaluation scores for given instructions and responses.

2. **`FailureDetectorEvaluator` (Class)**  
   - **Purpose**: Evaluates the quality of generated responses, detecting failures through pattern matching, ROUGE scoring, or LLM evaluation.

   **Key Methods**:
   - **`__init__(generator: BaseGenerator, max_workers: int = 4)`**:  
     - Initializes the evaluator with a generator and a thread pool for concurrency.  
     - Uses regex patterns to identify failure types and a ROUGE scorer for textual similarity.

   - **`is_failure(response: str) -> bool`**:  
     - Determines if a response exhibits predefined failure patterns.  

   - **`initial_evaluate(responses: List[str]) -> List[bool]`**:  
     - Asynchronously evaluates a batch of responses to detect failures based on predefined patterns.  
     - Returns a list of booleans, where `True` indicates a failure.

   - **`get_llm_eval(instruction: str, response: str) -> float`**:  
     - Uses an LLM to score a response against a given instruction asynchronously.  
     - Returns the score or an error message if evaluation fails.

   - **`get_rouge_eval(instruction_data: DataBase, responses: List[str]) -> Tuple[List[float], List[str]]`**:  
     - Calculates ROUGE-L similarity scores between responses and a dataset of instructions.  
     - Returns:  
       - `processed_instruction_metadata`: List of average ROUGE scores.  
       - `processed_instruction_data`: List of responses below a similarity threshold.

   - **`evaluate(instruction_data, responses: List[str], eval_type: str)`**:  
     - Evaluates responses using the specified method (`"llm"` or `"rouge"`).  
     - Parameters:  
       - `instruction_data`: The set of original instructions for comparison.  
       - `responses`: The generated responses to evaluate.  
       - `eval_type`: The evaluation method (`"llm"` or `"rouge"`).  
     - Returns:  
       - For `"llm"`, a list of scores.  
       - For `"rouge"`, metadata and filtered scores.  


5. ### `mod_evol` 
This module provides asynchronous methods for evolving and evaluating instructions using specified strategies and components.

#### Key Classes and Functions:
1. **`Evol` (Class)**  
   - **Purpose**: Handles the asynchronous evolution and evaluation of instructions using external components for generation and evaluation.

   **Key Methods**:
   - **`__init__(components: Dict[str, Any])`**:  
     - Initializes the `Evol` object with required components (e.g., evolver, evaluator).

   - **`evolve_batch_async(instruction_list, evolving_method, evol_epochs, evol_type)`**:  
     - Evolves a batch of instructions asynchronously over multiple epochs.  
     - Parameters:  
       - `instruction_list`: List of input instructions to evolve.  
       - `evolving_method`: List of evolution methods or prompts.  
       - `evol_epochs`: Number of evolution iterations.  
       - `evol_type`: Strategy for evolution (`"DEPTH"` for iterative evolution or `"BREADTH"` for parallel evolution).  
     - Returns:  
       - `history`: Detailed evolution history including intermediate stages.  
       - `results`: Final evolved instructions.

   - **`evaluate_batch_async(original_instruction_data, evolved_instructions, eval_type, threshold_score)`**:  
     - Evaluates a batch of evolved instructions against original data asynchronously.  
     - Parameters:  
       - `original_instruction_data`: Dataset of original instructions.  
       - `evolved_instructions`: Instructions to evaluate.  
       - `eval_type`: Evaluation type (`"rouge"` or `"llm"`).  
       - `threshold_score`: Score threshold to filter instructions.  
     - Returns:  
       - For `"llm"`, a filtered list of instructions below the threshold.  
       - For `"rouge"`, metadata and processed evaluation results.

6. ### `mod_instruckt`
This module facilitates the generation and post-processing of instruction batches using a generator model and an evaluator. It provides functionality to initialize batches, generate responses asynchronously, and refine outputs based on evaluator feedback.

#### Key Classes and Functions:
1. **`Instruckt` (Class)**  
   - **Purpose**: Handles the process of generating and evaluating instruction batches.

   **Key Methods**:
   - **`__init__(components: Dict[str, Any])`**:  
     - Initializes the `Instruckt` object with provided components (e.g., generator, evaluator).  
     - Attributes:  
       - `components`: A dictionary of functional components such as `generator` and `evaluator`.  
       - `generated_instructions`: Stores generated instructions.  
       - `generated_instruction_tokens`: Stores tokens of the generated instructions for further processing.

   - **`initialise_batch(database: DataBase) -> List[Any]`**:  
     - Prepares a batch of instruction prompts for generation based on data from the provided `DataBase` instance.  
     - Steps:  
       - Selects machine-generated and seed instructions based on database parameters.  
       - Formats the instructions into a structured prompt using the `INSTRUCT_PROMPT`.  
       - Returns a list of formatted batch input prompts.

   - **`generate_batch_response_async(batch_inputs: List[str]) -> List[str]`**:  
     - Asynchronously generates responses for a batch of input prompts.  
     - Steps:  
       - Utilizes the `generator` component to produce responses concurrently for all batch inputs.  
       - Extracts and cleans individual instruction lines from the responses.  
       - Returns a list of cleaned instructions.

   - **`post_process_batch_response_async(responses: List[str], instruction_database: DataBase) -> Tuple[List[Any], List[Any]]`**:  
     - Asynchronously post-processes the generated responses by evaluating their quality and filtering invalid instructions.  
     - Steps:  
       - Uses the `evaluator` component to validate each response (`initial_evaluate`).  
       - Evaluates filtered responses with a scoring mechanism (e.g., ROUGE) to refine the output (`evaluate`).  
       - Updates the `instruction_database` with processed results.  
       - Returns metadata and a list of processed instructions.  
