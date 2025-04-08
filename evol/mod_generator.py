from abc import ABC, abstractmethod
from typing import List, Optional, Sequence
import openai
from openai import OpenAI, AsyncOpenAI
from mod_dataclasses import OpenAIDecodingArguments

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



    
    