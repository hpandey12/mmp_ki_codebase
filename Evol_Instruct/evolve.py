import ast
from typing import List

import pandas as pd
import numpy as np
from enum import Enum

import time
import torch
from datasets import Dataset, DatasetDict
from transformers import pipeline
from transformers.pipelines.pt_utils import KeyDataset
from tqdm.auto import tqdm
from rouge_score import rouge_scorer
import markdown
from bs4 import BeautifulSoup
from datasets import load_dataset
import os, openai
class Mutation(Enum):
    FRESH_START = 0
    ADD_CONSTRAINTS = 1
    DEEPEN = 2
    CONCRETIZE = 3
    INCREASE_REASONING = 4
    #COMPLICATE = 5
    SWITCH_TOPIC = 5


class WizardLM:
    def __init__(
            self,
            llm_pipeline: pipeline = None,
            seed_data: List[str] = None,
            column_names: List[str] = ["instruction"],
            num_rows: int = 10,
            min_len_chars: int = 512,
            max_len_chars: int = 1024,
            verbose: bool = False,
    ):
        self.rouge_scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)

        """
        Open-Source Implementation of https://arxiv.org/abs/2304.12244

        :param llm_pipeline: Pipeline that takes a HF dataset containing one string column and returns a list of strings
        :param seed_data: Optional data to create Q:A pairs from, list of strings containing prompts
        :param num_rows: Number of desired Q:A pairs
        :param min_len_bytes: Lower limit for prompt length in bytes
        :param max_len_bytes: Upper limit for prompt length in bytes
        :param verbose: Whether to enable verbose printing.
        """
        self.llm_pipeline = llm_pipeline
        self.column_names = column_names
        self.num_rows = num_rows
        self.verbose = verbose
        self.seed_text_list = []
        self.seed_data = seed_data
        self.prompts = []
        self.final_prompts = []
        self.final_answers = []
        self.min_len_bytes = min_len_chars
        self.max_len_bytes = max_len_chars
        self.prompt_templates = dict()
        self.prompt_templates['base'] ='''generate a new software requirement, the new requirement should be diverse and different from the given requirement.
            The requirement should be written in English.
            The new requirement should be written in a clear and concise manner.
            The requirement should be unambiguous and Testable.
            
            ## GUIDELINES FOR NEW REQUIREMENT ##
            1. **No Abstract Concepts**: Refrain from incorporating abstract ideas such as "logging," "monitoring," "auditing," or "validation." Instead, focus on specific, measurable actions or conditions.
            2. **Do Not Overcomplicate**: Avoid overly complex sentences or convoluted logic that could confuse the reader or the tester.
            3. **Ensure Clarity**: Use straightforward language that can be easily understood. Ensure that the rewritten requirement is brief and to the point. Avoid unnecessary elaboration or repetition of information.
            4. **Use Explicit Variable Relationships**: Clearly define the relationships between variables without assuming prior knowledge. Specify how one variable affects another in a concrete manner.
            5. **Avoid Undefined Terms**: Do not introduce terms or variables that have not been clearly defined within the context of the requirement.
            6. **Be Testable**: Ensure that the requirement can be verified through testing. Each part of the requirement should allow for a clear pass/fail determination. Do not explicitly state how this verification should occur or that each condition should be validated independently.
            7. **No Emotional Language**: Avoid using language that implies emotional responses or subjective interpretations; focus on factual statements.
            8. **Do Not Include Implementation Details**: Refrain from specifying how the requirement should be implemented or that updates to variables will be reflected immediately; focus on what needs to be achieved instead.
            9. **Avoid Assumptions**: Do not make assumptions about user behavior or system state that are not clearly stated in the requirement.
            10. **Use Explicit Variable Names**: All additions to the requirement must use variable names.
            11. **Follow Naming Conventions**: Any new variables or conditions introduced should adhere to the naming conventions used in the original requirement.
            12. **Avoid Qualitative Instructions**: Do not include instructions or comments about how the requirement should be tested, validated, or confirmed. Do not demand that changes to variables be reflected in real time. Focus solely on the requirements themselves without referencing testing methods or expected outcomes.
            13. **No Testing Instructions**: Avoid instructions about how the requirement should be tested, independently or otherwise. The focus should be on the requirement itself, not the testing process.
            14. **Assume Real-time Updates**: It should be assumed that any changes to variables will be reflected in real-time, hence this should not be stated explicitly in the requirement.

'''
        #func_dev = "Write in Korean."
        self.prompt_translate = """
Generate a new diverse software requirement."

#Given Prompt#:
<PROMPT>
"""

        self.prompt_templates[Mutation.FRESH_START] = \
            self.prompt_templates['base'] + \
f"""Rewrite #Given Prompt# by generating a new diverse software requirement and create #New Prompt# based on the listed guidelines.  

#Given Prompt#:
<PROMPT>
"""

        #self.prompt_templates[Mutation.COMPLICATE] = \
        #    self.prompt_templates['base'] + \
#f"""Rewrite #Given Prompt# to make it slightly more complicated, and create #New Prompt#.  

#Given Prompt#:
#<PROMPT>
#"""

        self.prompt_templates[Mutation.ADD_CONSTRAINTS] = \
            self.prompt_templates['base'] + \
f"""Please add one more constraints/requirements into #Given Prompt# and create #New Prompt# that follows the listed guidelines.  

#Given Prompt#:
<PROMPT>
"""
#f"""Add a few more constraints or requirements to #Given Prompt#, and create #New Prompt#.

        self.prompt_templates[Mutation.DEEPEN] = \
            self.prompt_templates['base'] + \
f"""If #Given Prompt# contains inquiries about certain issues, the depth and breadth of the inquiry can be increased to create a #New Prompt#. The created #New Prompt# should follow the listed guidelines.

#Given Prompt#:
<PROMPT>
"""
#f"""Slightly increase the depth and breadth of #Given Prompt#, and create #New Prompt#.  

        self.prompt_templates[Mutation.CONCRETIZE] = \
            self.prompt_templates['base'] + \
f"""Make #Given Prompt# more concrete by replacing general concepts with more specific concepts to create #New Prompt#. The created #New Prompt# should follow the listed guidelines.

#Given Prompt#:
<PROMPT>
"""#Make #Given Prompt# slightly more concrete, and create #New Prompt#. 

        self.prompt_templates[Mutation.INCREASE_REASONING] = \
            self.prompt_templates['base'] + \
f"""If #Given Prompt# can be solved with just a few simple thinking processes, rewrite it to explicitly request multi-step reasoning, and create #New Prompt#. The created #New Prompt# should follow the listed guidelines.

#Given Prompt#:
<PROMPT>
"""

        self.prompt_templates[Mutation.SWITCH_TOPIC] = \
            self.prompt_templates['base'] + \
f"""Rewrite #Given Prompt# by switching the topic, keeping the domain and difficulty level similar, and create #New Prompt#. The created #New Prompt# should follow the listed guidelines.

#Given Prompt#:
<PROMPT>
"""
    def calculate_rouge_l(self, generated_texts: List[str], seed_texts: List[str]) -> float:
        total_score = 0.0
        for generated_text in generated_texts:
            scores = [self.rouge_scorer.score(generated_text, seed_text)['rougeL'].fmeasure for seed_text in seed_texts]
            total_score += max(scores)  # Use the highest score for each generated text
        average_score = total_score / len(generated_texts)
        return average_score
    
    def run(self):
        self.create_seed_prompts()
        self.create_prompts()
        self.create_answers()
        

        # import pickle
        # with open("prompts.pickle", "wb") as f:
        #     f.write(pickle.dumps(self.final_prompts))
        # with open("responses.pickle", "wb") as f:
        #     f.write(pickle.dumps(self.final_answers))
        list_qa = []
        for i in range(len(self.final_prompts)):
            if len(self.final_answers[i]) > 10:
                list_qa.append(
                    {
                        'input': self.final_prompts[i],
                        'output': self.final_answers[i],
                        'Average Similarity score': self.calculate_rouge_l(self.final_prompts[i], self.seed_data)
                    }
                )
        import json
        import uuid
        
        with open(f"{self.seed_data.replace('.jsonl', '').replace('json', '')}.%s.json" % str(uuid.uuid4())[:4], "wt") as f:
            f.write(json.dumps(list_qa, indent=2, ensure_ascii=False))

    def create_seed_prompts(self):
        """
        Turn self.seed_data into a list of strings of text self.source_text_list
        Each text string can represent as little as a word, or as much as document.
        Just has to be representative of some concept or body of text.

        :return: None
        """

        import os
        if isinstance(self.seed_data, str) and os.path.exists(self.seed_data):
            data = load_dataset("json", data_files=self.seed_data)
            self.seed_text_list = []
            for d in data['train']:
                s = ""
                if isinstance(self.column_names, str):
                    s = d[self.column_names]
                else:
                    for col in self.column_names:
                        s += d[col] + "\n"
                self.seed_text_list.append(s.strip())
            assert self.seed_text_list, "data import failed, got empty list"

    def create_prompts(self):
        print("Creating %d prompts." % self.num_rows)
        assert self.seed_text_list, "must have seed text list"
        t0 = time.time()
        self.prompts.clear()
        for i in range(self.num_rows):
            new_prompt = np.random.choice(self.seed_text_list)
            self.prompts.append(new_prompt)
        i = 0
        while self.mutate(i):
            print("Iteration: %d" % i)
            i += 1
        t1 = time.time()
        print("Done creating %d prompts in %.4f seconds." % (len(self.final_prompts), t1 - t0))
        print(self.final_prompts)

    def create_answers(self):
        print("Creating answers for %d prompts." % len(self.final_prompts))
        t0 = time.time()
        answer_prompt = '''
        Write a MATLAB code that generates the Simulink Model for the corresponding software requirement.
        
        ## Example Requirement ##
        the system shall always ensure if ((((stDoorOpen)==(stDoorClosed_C))&((stWindowOpen)==(stWindowClosed_C)))|(((stDoorOpen)==(stDoorLocked_C))&((stWindowOpen)==(stWindowLocked_C)))) then (bLockEngaged) else (!bLockEngaged)
        ## Example Output Code##
        % Create a new Simulink Model\nmodelName = 'LockSystemModel';\nopen_system(new_system(modelName));\n\n% Add blocks to the model\nadd_block('built-in/Constant', [modelName '/stDoorOpen'], 'Value', '0');\nadd_block('built-in/Constant', [modelName '/stWindowOpen'], 'Value', '0');\nadd_block('built-in/Constant', [modelName '/stDoorClosed_C'], 'Value', '1');\nadd_block('built-in/Constant', [modelName '/stWindowClosed_C'], 'Value', '1');\nadd_block('built-in/Constant', [modelName '/stDoorLocked_C'], 'Value', '2');\nadd_block('built-in/Constant', [modelName '/stWindowLocked_C'], 'Value', '2');\n\n% Add a logical block to evaluate the conditions\nadd_block('built-in/LogicalOperator', [modelName '/LogicalOperator'], 'Operator', 'Or');\n\n% Add blocks to represent the conditions\nadd_block('built-in/RelationalOperator', [modelName '/CheckDoorClosed'], 'Operator', '==');\nadd_block('built-in/RelationalOperator', [modelName '/CheckWindowClosed'], 'Operator', '==');\nadd_block('built-in/RelationalOperator', [modelName '/CheckDoorLocked'], 'Operator', '==');\nadd_block('built-in/RelationalOperator', [modelName '/CheckWindowLocked'], 'Operator', '==');\n\n% Connect blocks for the first part of the condition\nadd_line(modelName, 'stDoorOpen/1', 'CheckDoorClosed/1'); % stDoorOpen == stDoorClosed_C\nadd_line(modelName, 'stDoorClosed_C/1', 'CheckDoorClosed/2');\nadd_line(modelName, 'stWindowOpen/1', 'CheckWindowClosed/1'); % stWindowOpen == stWindowClosed_C\nadd_line(modelName, 'stWindowClosed_C/1', 'CheckWindowClosed/2');\n\n% Create second logical operation for locked conditions\nadd_line(modelName, 'stDoorOpen/1', 'CheckDoorLocked/1'); % stDoorOpen == stDoorLocked_C\nadd_line(modelName, 'stDoorLocked_C/1', 'CheckDoorLocked/2');\nadd_line(modelName, 'stWindowOpen/1', 'CheckWindowLocked/1'); % stWindowOpen == stWindowLocked_C\nadd_line(modelName, 'stWindowLocked_C/1', 'CheckWindowLocked/2');\n\n% Connect from conditions to the logical operator\nadd_line(modelName, 'CheckDoorClosed/1', 'LogicalOperator/1'); % First condition\nadd_line(modelName, 'CheckWindowClosed/1', 'LogicalOperator/1'); % Second condition\nadd_line(modelName, 'CheckDoorLocked/1', 'LogicalOperator/2'); % Third condition\nadd_line(modelName, 'CheckWindowLocked/1', 'LogicalOperator/2'); % Fourth condition\n\n% Add a NOT block to produce !bLockEngaged\nadd_block('built-in/LogicalOperator', [modelName '/NotBlock'], 'Operator', 'Not');\nadd_line(modelName, 'LogicalOperator/1', 'NotBlock/1');\n\n% Add a final logical operator to handle engagement signal\nadd_block('built-in/LogicalOperator', [modelName '/FinalLockEngagement'], 'Operator', 'Or');\nadd_line(modelName, 'LogicalOperator/1', 'FinalLockEngagement/1'); % bLockEngaged condition\nadd_line(modelName, 'NotBlock/1', 'FinalLockEngagement/2'); % !bLockEngaged condition\n\n% Add output block for bLockEngaged\nadd_block('built-in/Out1', [modelName '/bLockEngaged']);\nadd_line(modelName, 'FinalLockEngagement/1', 'bLockEngaged/1');\n\n% Save the model\nsave_system(modelName);\nclose_system(modelName);"
        
        ## Example Requirement ##
        when (!bRlvCompRx) the system shall always satisfy stTqRgnBrkActInvld = stRgnBrkNotIni_C\nelse the system shall always satisfy if (bRgnBrkDiReq) then stTqRgnBrkActInvld = stRgnBrkFlt_C and if not then stTqRgnBrkActInvld = stRgnBrkNorm_C
        ## Example Output Code##
        %Create a new Simulink Model\nmodel_name = 'RgnTqAct';\nopen_system(new_system(model_name));\n\n%Add Blocks\nadd_block('simulink/Sources/In1', [model_name '/bRlvCompRx']);\nadd_block('simulink/Sources/In1', [model_name '/bRgnBrkDiReq']);\nadd_block('simulink/Sources/Constant', [model_name '/stRgnBrkNotIni_C'], 'Value', '-1');\nadd_block('simulink/Sources/Constant', [model_name '/stRgnBrkFlt_C'], 'Value', '99');\nadd_block('simulink/Sources/Constant', [model_name '/stRgnBrkNorm_C'], 'Value', '5');\nadd_block('simulink/Sinks/Out1', [model_name '/stTqRgnBrkActInvld']);\n\n%Add Operators\nadd_block('simulink/Signal Routing/Switch', [model_name '/Switch1']);\nadd_block('simulink/Signal Routing/Switch', [model_name '/Switch2']);\nadd_block('simulink/Logic and Bit Operations/Logical Operator', [model_name '/NOT1'], 'Operator', 'NOT');\n\n%Add Lines\nadd_line(model_name, 'bRgnBrkDiReq/1', 'Switch1/2');\nadd_line(model_name, 'stRgnBrkFlt_C/1', 'Switch1/1');\nadd_line(model_name, 'stRgnBrkNorm_C/1', 'Switch1/3');\nadd_line(model_name, 'bRlvCompRx/1', 'NOT1/1');\nadd_line(model_name, 'NOT1/1', 'Switch2/2');\nadd_line(model_name, 'stRgnBrkNotIni_C/1', 'Switch2/1');\nadd_line(model_name, 'Switch1/1', 'Switch2/3');\nadd_line(model_name, 'Switch2/1', 'stTqRgnBrkActInvld/1');\n\n%Arrange System\nSimulink.BlockDiagram.arrangeSystem(model_name);

        ## Example Requirement ##
        When the condition (bDeactvtBrkPedlInvldDet) is true, the system must ensure that the value of bBrkPedlInvld is always equal to uDeactvtBrkPedlInvld_C. Conversely, when (bDeactvtBrkPedlInvldDet) is false, the system must satisfy the following: if (bBrkPrsPercCalcn) is true, then bBrkPedlInvld must be set to bBrkCylInvld; otherwise, bBrkPedlInvld must be set to bBrkPedlSenInvld.
        ## Example Output Code##
        %Create a new Simulink Model\nmodel_name = 'BrkPedlInvldEvln';\nopen_system(new_system(model_name));\n\n%Add Blocks\nadd_block('simulink/Sources/In1', [model_name, '/bBrkCylInvld']);\nadd_block('simulink/Sources/In1', [model_name, '/bBrkPedlSenInvld']);\nadd_block('simulink/Sources/In1', [model_name, '/bBrkPrsPercCalcn']);\nadd_block('simulink/Sources/In1', [model_name, '/bDeactvtBrkPedlInvldDet']);\nadd_block('simulink/Sources/Constant', [model_name '/uDeactvtBrkPedlInvld_C'], 'Value', '0');\nadd_block('simulink/Sinks/Out1', [model_name '/bBrkPedlInvld']);\n\n%Add Operators\nadd_block('simulink/Signal Routing/Switch', [model_name '/Switch1']);\nadd_block('simulink/Signal Routing/Switch', [model_name '/Switch2']);\n\n%Add lines\nadd_line(model_name, 'bBrkPrsPercCalcn/1', 'Switch1/2');\nadd_line(model_name, 'bBrkCylInvld/1', 'Switch1/1');\nadd_line(model_name, 'bBrkPedlSenInvld/1', 'Switch1/3');\nadd_line(model_name, 'bDeactvtBrkPedlInvldDet/1', 'Switch2/2');\nadd_line(model_name, 'uDeactvtBrkPedlInvld_C/1', 'Switch2/1');\nadd_line(model_name, 'Switch1/1', 'Switch2/3');\nadd_line(model_name, 'Switch2/1', 'bBrkPedlInvld/1');\n\n%Arrange the blocks\nSimulink.BlockDiagram.arrangeSystem(model_name);
        '''
        modified_prompts = [answer_prompt + "\n" + prompt for prompt in self.final_prompts]
        ds = self.convert_list_to_dataset(modified_prompts)
        self.final_answers = self.llm_pipeline(ds['train'])
        t1 = time.time()
        print("Done creating answers for %d prompts in %.4f seconds." % (ds['train'].num_rows, t1 - t0))

    def convert_list_to_dataset(self, text_list):
        df = pd.DataFrame({'text': text_list})
        ds = DatasetDict()
        ds['train'] = Dataset.from_pandas(df)
        return ds

    def mutate(self, iteration):
        assert len(self.prompts) == self.num_rows
        list_prompts = []
        mutations = []
        for i in range(self.num_rows):
            mutation = np.random.choice(Mutation)
            mutations.append(mutation)
            # if mutation == Mutation.FRESH_START:
            #     mutation = Mutation.COMPLICATE
            before = self.prompts[i]
            prompt = self.prompt_templates[mutation].replace("<PROMPT>", before)
            list_prompts.append(prompt)

        ds = self.convert_list_to_dataset(list_prompts)
        assert ds['train'].num_rows == len(list_prompts) == self.num_rows == len(self.prompts)
        t0 = time.time()
        after = self.llm_pipeline(ds['train'])
        assert len(after) == self.num_rows
        t1 = time.time()
        print("took %.4f seconds" % (t1 - t0))

        for i in range(len(after)):
            after[i] = after[i].split("Prompt#:")[-1].strip()
            for pp in ['New Prompt:\n', 'New Prompt: ']:
                if after[i][:len(pp)] == pp:
                    after[i] = after[i][len(pp):]
            after[i] = after[i].strip()
            use_new_prompt, why = self.change_approved(self.prompts[i], after[i])
            if self.verbose:
                print("===========================")
                print("Old Prompt: %s" % self.prompts[i])
                print("Mutation: %s" % mutations[i].name)
                print("New Prompt: %s" % after[i])
                print("===========================")

            if use_new_prompt:
                if self.max_len_bytes >= len(after[i]) >= self.min_len_bytes:
                    self.final_prompts.append(after[i])
                    print("Prompt was accepted, now have %d good prompts." % len(self.final_prompts))
                    self.prompts[i] = np.random.choice(self.seed_text_list)
                    print("Creating new prompt.")
                else:
                    self.prompts[i] = after[i]
                    print("Prompt was successfully modified.")
            else:
                print("Mutation rejected, will try again. Reason: %s" % why)
            print("", flush=True)
        return len(self.final_prompts) < self.num_rows

    def change_approved(self, before, after):
        #if before == after:
        #    return False, "same"
        if after.count('\n') > after.count(" ") * 2:
            return False, "too many lines"
        if after.count('\n') == after.count("- ") > 10:
            return False, "too many items"
        if self.prompt_templates['base'] and self.prompt_templates['base'] in after:
            return False, "prompt leaked 1"
        if "#New Prompt#" in after:
            return False, "prompt leaked 2"
        if "new prompt" in after.lower():
            return False, "prompt leaked 3"
        if "openai" in after.lower():
            return False, "AI"
        if "gpt" in after.lower() and "gpt" not in before.lower():
            return False, "AI"
        # if "죄송하지만" in after.lower() and "죄송" not in before.lower() and len(after) < len(before):
        #     return False, "sorry"
        if False:
            # too slow in general, not needed
            prompt = """Are the two following prompts equal to each other?
To be equal, they must meet two requirements:
1. Both prompts have the same constraints and requirements.
2. Both prompts have the same depth and breath of the inquiry.
First prompt: %s
Second prompt: %s
Answer with 'Equal' or 'Not Equal'. No need to explain the reason.""" % (before, after)
            answer = self.llm_pipeline(prompt)
            if 'not equal' not in answer.lower():
                return False, "equal"
        return True, "ok"


class ChatGPTPipeline:
    def __init__(self, model):
        self.model = model
        os.environ["OPENAI_API_KEY"] = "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"
        
    def __call__(self, dataset):
        ret = []
        gen_count = 0
        for d in dataset:
            response = None
            count = 0
            while not response and count < 3:
                try:
                    response = openai.chat.completions.create(
                        # model="gpt-3.5-turbo-0613",
                        model=self.model,
                        messages=[{"role": "user", "content": d['text']}],
                    )
                except:
                    count += 1
                    print('chatgpt_error')
            if response:
                ret.append(response.choices[0].message.content)
            else:
                ret.append("")
            gen_count += 1
            if gen_count % 10 == 0:
                print(gen_count)
        return ret

# class GradioClientPipeline:
#     def __init__(self, host, **kwargs):
#         from gradio_client import Client
#         self.client = Client(host)
#         self.kwargs = kwargs

#     def __call__(self, dataset):
#         ret = []
#         for d in dataset:
#             self.kwargs['instruction_nochat'] = d['text']
#             res = self.client.predict(
#                 str(dict(self.kwargs)),
#                 api_name='/submit_nochat_api'
#             )
#             ret.append(md_to_text(ast.literal_eval(res)['response']))
#         return ret


# def md_to_text(md, do_md_to_text=True):
#     if not do_md_to_text:
#         return md
#     assert md is not None, "Markdown is None"
#     html = markdown.markdown(md)
#     soup = BeautifulSoup(html, features='html.parser')
#     return soup.get_text()


# class HFPipeline:
#     def __init__(self, model, max_new_tokens=None, batch_size=None, **kwargs):
#         from transformers import AutoTokenizer, AutoModelForCausalLM
#         print("loading tokenizer")
#         tokenizer = AutoTokenizer.from_pretrained(model, padding_side="left")
#         print("loading model")
#         model_obj = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16, device_map="auto")
#         pad_token_id = model_obj.config.eos_token_id
#         del model_obj
#         print("loading pipeline")
#         self.pipeline = pipeline(
#             model=model,
#             tokenizer=tokenizer,
#             torch_dtype=torch.bfloat16,
#             trust_remote_code=True,
#             device_map="auto",
#             **kwargs,
#         )
#         print("loading pipeline done.")
#         self.pipeline.tokenizer.pad_token_id = pad_token_id
#         self.max_new_tokens = max_new_tokens
#         self.batch_size = batch_size

    # def __call__(self, dataset):
    #     """
    #     Passes dataset to LLM and returns the responses.
    #     :param dataset:  Hugging Face dataset containing a 'text' column with prompts.
    #     :return: list of strings with responses.
    #     """
    #     ret = []
    #     for i, out in enumerate(tqdm(
    #             self.pipeline(
    #                 KeyDataset(dataset, "text"),
    #                 max_new_tokens=self.max_new_tokens,
    #                 batch_size=self.batch_size,
    #             )
    #     )):
    #         # remove input in case pipeline is using completion/plain prompt
    #         response = out[0]["generated_text"]
    #         response = response.replace(dataset[i]['text'], '').strip()
    #         ret.append(response)
    #     return ret

import argparse
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Options')
    parser.add_argument("--seed_file", type=str)
    parser.add_argument("--column_names", nargs='+', default="instruction")
    parser.add_argument("--num_rows", type=int, default=4)
    parser.add_argument("--min_len_chars", type=int, default=32)
    parser.add_argument("--max_len_chars", type=int, default=2048)
    parser.add_argument("--openai_model", type=str, default="gpt-4o")
    
    args = parser.parse_args()

    llm_pipeline = ChatGPTPipeline(args.openai_model)

    wizardlm = WizardLM(
        llm_pipeline=llm_pipeline,
        seed_data=args.seed_file,
        column_names=args.column_names,
        num_rows=args.num_rows,
        min_len_chars=args.min_len_chars,
        max_len_chars=args.max_len_chars,
        verbose=True,
    )
    wizardlm.run()

# python evolve.py --seed_file alpaca_data.json --column_names instruction input --num_rows 1000
# python evolve.py --seed_file article_base_instruction.jsonl --column_names Instruction --max_len_chars 2048

# def test_check():
#     import pickle
#     with open("prompts.pickle", "rb") as f:
#         X = pickle.loads(f.read())
#         print(X)