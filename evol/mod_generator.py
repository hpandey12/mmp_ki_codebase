# This code provides a set of classes for text generation using different backends:
# 1) OpenAI's newer ChatCompletion endpoints
# 2) OpenAI's older text completion endpoints (legacy)
# 3) Locally hosted Hugging Face models

from abc import ABC, abstractmethod
from typing import List, Optional, Sequence, Dict, Union
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
from openai import OpenAI, AsyncOpenAI
from mod_dataclasses import OpenAIDecodingArguments
import torch

class BaseGenerator(ABC):
    """
    Base class defining two methods:
    1) 'generate': A synchronous text generation method.
    2) 'agenerate': An asynchronous text generation method.
    Any class inheriting from BaseGenerator must implement both methods.
    """
    
    @abstractmethod
    def generate(self, prompt_or_messages: Union[str, List[Dict[str, str]]], 
                 system_prompt: str = "You are a helpful AI assistant.") -> str:
        """
        Synchronous method to generate text from a prompt or messages.
        Must be implemented by subclasses.
        """
        pass
    
    async def agenerate(self, prompt_or_messages: Union[str, List[Dict[str, str]]], 
                        system_prompt: str = "You are a helpful AI assistant."):
        """
        Asynchronous method to generate text from a prompt or messages.
        Can be overridden by subclasses to provide async functionality.
        """
        pass

# Generator using OpenAI ChatCompletion endpoints
class OpenAIGenerator(BaseGenerator):
    """
    This class uses the 'OpenAI' and 'AsyncOpenAI' clients to communicate with
    the newer OpenAI ChatCompletion endpoints. It provides both synchronous
    and asynchronous methods for generating responses.
    """

    def __init__(self, api_key: str = None, decoding_args: OpenAIDecodingArguments = None) -> None:
        # 'self.client' is used for synchronous requests
        self.client = OpenAI(api_key=api_key)
        # 'self.aclient' is used for asynchronous requests
        self.aclient = AsyncOpenAI(api_key=api_key)
        # Store decoding arguments (e.g., temperature, max tokens, etc.)
        self.decoding_args = decoding_args
    
    def generate(self, prompt_or_messages: Union[str, List[Dict[str, str]]], 
                 system_prompt: str = "You are a helpful AI assistant."):
        """
        Synchronously call the ChatCompletion endpoint using either a single
        string prompt or a list of role-content dicts.
        """
        # Convert the decoding arguments into a dictionary for the API call
        shared_kwargs = dict(**self.decoding_args.__dict__)
        
        # If only a string is provided, construct a minimal list of messages
        if isinstance(prompt_or_messages, str):
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt_or_messages}
            ]
        else:
            # If it's already a list of messages, prepend the system prompt
            messages = [{"role": "system", "content": system_prompt}] + prompt_or_messages
        
        # Create a chat completion using the OpenAI API
        response = self.client.chat.completions.create(
            messages=messages,
            **shared_kwargs
        )
        # Return the text of the first response
        return response.choices[0].message.content     
    
    async def agenerate(self, prompt_or_messages: Union[str, List[Dict[str, str]]], 
                        system_prompt: str = "You are a helpful AI assistant."):
        """
        Asynchronously generate a response using OpenAI's ChatCompletion API.
        """
        # Same approach as 'generate' but with the asynchronous client
        shared_kwargs = dict(**self.decoding_args.__dict__)
        try:
            # Check if input is a string or a list of messages
            if isinstance(prompt_or_messages, str):
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt_or_messages}
                ]
            else:
                messages = [{"role": "system", "content": system_prompt}] + prompt_or_messages
            
            # Create a chat completion asynchronously
            response = await self.aclient.chat.completions.create(
                messages=messages,
                **shared_kwargs
            )
            # Return the generated content
            return response.choices[0].message.content
        except Exception as e:
            # Catch any errors and return them as a string
            return f"## Error in open ai generator agenerate ## {e}"
        
# Generator class for older (legacy) OpenAI completion API
class OpenAI_Legacy_Generator(BaseGenerator):
    """
    Uses the older text completion endpoints (non-chat) with 'OpenAI' and 'AsyncOpenAI'.
    This can be useful when using older models or older API endpoints.
    """

    def __init__(self, api_key: str = None, decoding_args: OpenAIDecodingArguments = None) -> None:
        # Again, we have both synchronous and asynchronous clients
        self.client = OpenAI(api_key=api_key)
        self.aclient = AsyncOpenAI(api_key=api_key)
        self.decoding_args = decoding_args

        # Some older arguments may be named differently, so we handle that here
        if "max_completion_tokens" in self.decoding_args.__dict__:
            self.decoding_args.__dict__["max_tokens"] = self.decoding_args.__dict__.pop("max_completion_tokens")

    def generate(self, prompt_or_messages: Union[str, List[Dict[str, str]]], 
                 system_prompt: str = "You are a helpful AI assistant."):
        """
        Synchronously generate text using the older text completion APIs.
        Input can be a single string or a list of messages.
        We'll convert everything into a single prompt string.
        """
        # Prepare decoding arguments
        shared_kwargs = dict(**self.decoding_args.__dict__)
        
        # Build messages if given a single string
        if isinstance(prompt_or_messages, str):
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt_or_messages}
            ]
        else:
            messages = [{"role": "system", "content": system_prompt}] + prompt_or_messages

        # Convert the messages into a custom format recognized by the older endpoints
        formatted_prompt = ""
        for message in messages:
            formatted_prompt += f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
        # Add a signal that we now expect an assistant response
        formatted_prompt += "<|im_start|>assistant\n"

        # Use text completions API
        response = self.client.completions.create(
            prompt=formatted_prompt,
            **shared_kwargs
        )
        # Return the stripped text from the completion
        return response.choices[0].text.strip()

    async def agenerate(self, prompt_or_messages: Union[str, List[Dict[str, str]]], 
                        system_prompt: str = "You are a helpful AI assistant."):
        """
        Asynchronous version of the older text completion API call. 
        """
        shared_kwargs = dict(**self.decoding_args.__dict__)
        
        # Convert a single string input to a list of messages
        if isinstance(prompt_or_messages, str):
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt_or_messages}
            ]
        else:
            messages = [{"role": "system", "content": system_prompt}] + prompt_or_messages

        # Format messages into a single string
        formatted_prompt = ""
        for message in messages:
            formatted_prompt += f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
        formatted_prompt += "<|im_start|>assistant\n"

        try:
            # Create an asynchronous completion
            response = await self.aclient.completions.create(
                prompt=formatted_prompt,
                **shared_kwargs
            )
            return response.choices[0].text.strip()
        except Exception as e:
            return f"## Error in open ai legacy generator agenerate ## {e}"

# Generator for locally hosted or Hugging Face-based models
class HuggingFaceGenerator(BaseGenerator):
    """
    This class allows local or remote Hugging Face models to be used for 
    text generation. It loads a specified model and tokenizer, then generates 
    responses based on the given prompts or messages.
    """
    def __init__(self, hf_token, decoding_args: dict = None, device: str = None):
        """
        :param hf_token: Token to access private Hugging Face model repositories.
        :param decoding_args: Dictionary for generation settings like temperature, top_p, etc.
        :param device: Whether to run on 'cuda' (GPU) or 'cpu'. If not specified, it tries GPU first.
        """
        # Automatically detect device if not provided
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")

        # If no model is specified, default to 'gpt2'
        if not decoding_args.model:
            decoding_args.model = "gpt2"
        
        # Load the model and tokenizer from Hugging Face
        self.model = AutoModelForCausalLM.from_pretrained(
            decoding_args.model, 
            token=hf_token
        ).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(decoding_args.model)

        # A custom template for "chat-like" prompts, though Hugging Face models
        # might not strictly require role-based prompts
        self.tokenizer.chat_template = (
            "{% if not add_generation_prompt is defined %}"
            "{% set add_generation_prompt = false %}"
            "{% endif %}"
            "{% for message in messages %}"
            "{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n'}}"
            "{% endfor %}"
            "{% if add_generation_prompt %}"
            "{{ '<|im_start|>assistant\\n' }}"
            "{% endif %}"
        )
        
        # If decoding args are not provided, set some defaults
        self.decoding_args = decoding_args if decoding_args else {
            "temperature": 0.7,
            "top_p": 0.85,
            "max_new_tokens": 2048
        }

    def generate(self, prompt_or_messages: Union[str, List[Dict[str, str]]], 
                 system_prompt: str = "You are a helpful AI assistant."):
        """
        Synchronously generate text using a Hugging Face model.
        You can pass in a string prompt or a list of messages. 
        The method combines them into a single string prompt internally.
        """
        try:
            # Check if the user provided a string or a list of messages
            if isinstance(prompt_or_messages, str):
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt_or_messages}
                ]
            else:
                # If it's already a list, prepend the system prompt
                messages = [{"role": "system", "content": system_prompt}] + prompt_or_messages

            # The 'apply_chat_template' method helps format the messages 
            # into a single string prompt if needed
            tokenis = self.tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )

            # Convert the prompt into token IDs and move them to the correct device
            inputs = self.tokenizer(tokenis, return_tensors="pt").to(self.device)

            # Generate output tokens with the model
            output_ids = self.model.generate(**inputs, **self.decoding_args)

            # Decode the tokens back to text
            response = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
            # Return both the text and the raw output tokens if needed
            return response, output_ids
        
        except Exception as e:
            # Catch any issues and return an error message
            return f"## Error in hugging face generator generate ## {e}"