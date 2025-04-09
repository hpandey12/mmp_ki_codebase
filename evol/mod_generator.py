from abc import ABC, abstractmethod
from typing import List, Optional, Sequence
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
from openai import OpenAI, AsyncOpenAI
from mod_dataclasses import OpenAIDecodingArguments

import torch
class BaseGenerator(ABC):
    @abstractmethod
    def generate(self, prompt: str, system_prompt: Optional[str] = "You are a helpful AI assistant.", temperature: Optional[float] = 0.5) -> str:
        pass
    
    async def agenerate(self, prompt: str, system_prompt: Optional[str] = "You are a helpful AI assistant.", temperature: Optional[float] = 0.5):
        pass

class OpenAIGenerator(BaseGenerator):
    def __init__(self, api_key: str = None, decoding_args: OpenAIDecodingArguments = None) -> None:
        self.client = OpenAI(api_key=api_key)
        self.aclient = AsyncOpenAI(api_key=api_key)
        self.decoding_args = decoding_args
    
    
    def generate(self, prompt: str, system_prompt: str = "You are a helpful AI assistant."):
        shared_kwargs = dict(
                    **self.decoding_args.__dict__,
                )
        response = self.client.chat.completions.create(
            messages=[
                {"role": "system",
                 "content": system_prompt
                },
                {"role": "user",
                 "content": prompt
                }
            ],
            **shared_kwargs)
        #print(response.choices[0].message.content) # For Debuging
        return response.choices[0].message.content
    
    async def agenerate(self, prompt: str, system_prompt: str = "You are a helpful AI assistant."):
        shared_kwargs = dict(
                    **self.decoding_args.__dict__,
                )
        try:
            response = await self.aclient.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                **shared_kwargs)
            return response.choices[0].message.content
        except Exception as e:
            return f"## Error in open ai generator agenerate ## {e}"
        
            #return f"## Error ## {e}"


class OpenAI_Legacy_Generator(BaseGenerator):
    def __init__(self, api_key: str = None, decoding_args: OpenAIDecodingArguments = None) -> None:
        self.client = OpenAI(api_key=api_key)
        self.aclient = AsyncOpenAI(api_key=api_key)
        self.decoding_args = decoding_args
        if "max_completion_tokens" in self.decoding_args.__dict__:
            self.decoding_args.__dict__["max_tokens"] = self.decoding_args.__dict__.pop("max_completion_tokens")


    def generate(self, prompt: str, system_prompt: str = "You are a helpful AI assistant."):
        formatted_prompt = f"{system_prompt}\n\n##### Instruction #### \n{prompt}\n\n #### Output ####\n"

        shared_kwargs = dict(
            **self.decoding_args.__dict__,
        )

        response = self.client.completions.create(
            prompt=formatted_prompt,  # Use text completion API
            **shared_kwargs
        )
        return response.choices[0].text.strip()

    async def agenerate(self, prompt: str, system_prompt: str = "You are a helpful AI assistant."):
        formatted_prompt = f"{system_prompt}\n\n##### Instruction #### \n{prompt}\n\n #### Output ####\n"

        shared_kwargs = dict(
            **self.decoding_args.__dict__,
        )

        try:
            response = await self.aclient.completions.create(
                prompt=formatted_prompt,  # Use text completion API
                **shared_kwargs
            )
            return response.choices[0].text.strip()
        except Exception as e:
            return f"## Error in open ai legacy generator agenerate ## {e}"




#class HuggingFaceGenerator(BaseGenerator):
#    def __init__(self, model_name: str = 'gpt2', decoding_args: dict = None) -> None:
#        self.model_name = model_name
#        self.decoding_args = decoding_args or {}
#        
#        # Initialize tokenizer and generator
#        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
#        self.generator = pipeline('text-generation', model=self.model_name)#
#
#    def generate(self, prompt: str):
#        
#            inputs = self.tokenizer(prompt, return_tensors='pt')
#            
#            response = self.generator(inputs, **self.decoding_args)
#            
#            # Return generated text
#            return response
#            #return response[0]['generated_text']
        
        
    
class HuggingFaceGenerator(BaseGenerator):
    def __init__(self, model_name: str = "meta-llama/Llama-2-7b-chat-hf", device: str = None, decoding_args: dict = None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device)

        self.decoding_args = decoding_args if decoding_args else {
            "temperature": 0.7,
            "top_p": 0.85,
            "max_new_tokens": 2048
        }

    def generate(self, prompt: str, system_prompt: str = "You are a helpful AI assistant."):
        try:
            # Format prompt (Hugging Face models don't use structured messages)
            formatted_prompt = f"{system_prompt}\n\nUser: {prompt}\nAssistant:"

            inputs = self.tokenizer(formatted_prompt, return_tensors="pt").to(self.device)

            output_ids = self.model.generate(**inputs, **self.decoding_args)
            response = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
            return response, output_ids
        #return response[len(formatted_prompt):].strip()  # Remove input prompt from output
        except Exception as e:
            return f"## Error in hugging face generator generate ## {e}"
