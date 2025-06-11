from abc import ABC, abstractmethod
from typing import List, Optional, Sequence, Dict, Union
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
from openai import OpenAI, AsyncOpenAI
from mod_dataclasses import OpenAIDecodingArguments

import torch
class BaseGenerator(ABC):
    @abstractmethod
    def generate(self, prompt_or_messages: Union[str, List[Dict[str, str]]], system_prompt: str = "You are a helpful AI assistant.") -> str:
        pass
    
    async def agenerate(self, prompt_or_messages: Union[str, List[Dict[str, str]]], system_prompt: str = "You are a helpful AI assistant."):
        pass

class OpenAIGenerator(BaseGenerator):
    def __init__(self, api_key: str = None, decoding_args: OpenAIDecodingArguments = None) -> None:
        self.client = OpenAI(api_key=api_key)
        self.aclient = AsyncOpenAI(api_key=api_key)
        self.decoding_args = decoding_args
    
    def generate(self, prompt_or_messages: Union[str, List[Dict[str, str]]], system_prompt: str = "You are a helpful AI assistant."):
        shared_kwargs = dict(
                    **self.decoding_args.__dict__,
                )
        if isinstance(prompt_or_messages, str):
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt_or_messages}
            ]
        else:
            messages = [{"role": "system", "content": system_prompt}] + prompt_or_messages
        response = self.client.chat.completions.create(
            messages= messages,
            **shared_kwargs)
        #print(response.choices[0].message.content) # For Debuging
        return response.choices[0].message.content     
     
    
    async def agenerate(self, prompt_or_messages: Union[str, List[Dict[str, str]]], system_prompt: str = "You are a helpful AI assistant."):
        shared_kwargs = dict(
                    **self.decoding_args.__dict__,
                )
        try:
            if isinstance(prompt_or_messages, str):
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt_or_messages}
                ]
            else:
                messages = [{"role": "system", "content": system_prompt}] + prompt_or_messages
            #print(messages)
            response = await self.aclient.chat.completions.create(
                messages= messages,
            **shared_kwargs)
            return response.choices[0].message.content
        except Exception as e:
            return f"## Error in open ai generator agenerate ## {e}"
        
class OpenAI_Legacy_Generator(BaseGenerator):
    def __init__(self, api_key: str = None, decoding_args: OpenAIDecodingArguments = None) -> None:
        self.client = OpenAI(api_key=api_key)
        self.aclient = AsyncOpenAI(api_key=api_key)
        self.decoding_args = decoding_args
        if "max_completion_tokens" in self.decoding_args.__dict__:
            self.decoding_args.__dict__["max_tokens"] = self.decoding_args.__dict__.pop("max_completion_tokens")


    def generate(self, prompt_or_messages: Union[str, List[Dict[str, str]]], system_prompt: str = "You are a helpful AI assistant."):
        shared_kwargs = dict(
            **self.decoding_args.__dict__,
        )
        if isinstance(prompt_or_messages, str):
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt_or_messages}
            ]
        else:
            messages = [{"role": "system", "content": system_prompt}] + prompt_or_messages

        formatted_prompt = ""
        for message in messages:
            formatted_prompt += f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
        formatted_prompt += "<|im_start|>assistant\n"

        response = self.client.completions.create(
            prompt=formatted_prompt,  # Use text completion API
            **shared_kwargs
        )
        return response.choices[0].text.strip()

    async def agenerate(self, prompt_or_messages: Union[str, List[Dict[str, str]]], system_prompt: str = "You are a helpful AI assistant."):
        #formatted_prompt = f"{system_prompt}\n\n##### Instruction #### \n{prompt}\n\n #### Output ####\n"
        shared_kwargs = dict(
            **self.decoding_args.__dict__,
        )
        if isinstance(prompt_or_messages, str):
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt_or_messages}
            ]
        else:
            messages = [{"role": "system", "content": system_prompt}] + prompt_or_messages

        formatted_prompt = ""
        for message in messages:
            formatted_prompt += f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
        formatted_prompt += "<|im_start|>assistant\n"

        try:
            response = await self.aclient.completions.create(
                prompt=formatted_prompt,  # Use text completion API
                **shared_kwargs
            )
            return response.choices[0].text.strip()
        except Exception as e:
            return f"## Error in open ai legacy generator agenerate ## {e}"

class HuggingFaceGenerator(BaseGenerator):
    def __init__(self, hf_token, decoding_args: dict = None, device: str = None):#model_name: str = "meta-llama/Llama-2-7b-chat-hf",
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        if not decoding_args.model:
            decoding_args.model = "gpt2"
        
        self.model = AutoModelForCausalLM.from_pretrained(decoding_args.model, token= hf_token).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(decoding_args.model)
        self.tokenizer.chat_template = "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
        

        self.decoding_args = decoding_args if decoding_args else {
            "temperature": 0.7,
            "top_p": 0.85,
            "max_new_tokens": 2048
        }

    def generate(self, prompt_or_messages: Union[str, List[Dict[str, str]]], system_prompt: str = "You are a helpful AI assistant."):
        try:
            # Format prompt (Hugging Face models don't use structured messages)
            if isinstance(prompt_or_messages, str):
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt_or_messages}
                ]
            else:
                messages = [{"role": "system", "content": system_prompt}] + prompt_or_messages
            formatted_prompt = messages
            tokenis = self.tokenizer.apply_chat_template(formatted_prompt, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(tokenis, return_tensors="pt").to(self.device)

            output_ids = self.model.generate(**inputs, **self.decoding_args)
            response = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
            return response, output_ids
        #return response[len(formatted_prompt):].strip()  # Remove input prompt from output
        except Exception as e:
            return f"## Error in hugging face generator generate ## {e}"
