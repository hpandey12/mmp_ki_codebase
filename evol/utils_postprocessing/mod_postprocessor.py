import json
import os
import pandas
import re
import dataclasses 
import numpy
import random
from typing import List


@dataclasses.dataclass
class DirectoryInfo(object):
    input_dir: str = None
    json_name: str = None
    output_dir: str = None

class postProcessor():
    def __init__(self, directory_info: DirectoryInfo = None) -> None:
        self.directory_info = directory_info
        if not os.path.exists(self.directory_info.output_dir):
            os.makedirs(self.directory_info.output_dir)
        try:
            json_path = os.path.join(self.directory_info.input_dir, self.directory_info.json_name)
            self.working_frame = pandas.read_json(json_path)
        except FileNotFoundError:
            print(f'file not found yo: {json_path}')
        

    def return_data(self, idx: int = None):
        def formatText(text):
            text = text.replace(r"\n\n", "\n")
            text = text.replace(r"\n", "\n")
            text = text.lstrip()
            return text

        def formatOutputCode(text):
            pattern = re.compile(r"(?=%)(.*?)(?=\(model_name\);)", re.DOTALL)
            result = pattern.search(text)
            if result:
                cleaned_string = result.group(0).strip()
                cleaned_string = formatText(cleaned_string)
                return cleaned_string
            else:
                raise Exception("couldn't format output code")
        
        # Validate input parameters
        if idx is None:
            raise ValueError("Provide 'idx'")

        id = self.working_frame[self.working_frame['idx'] == idx].index.item()
        instruction = formatText(self.working_frame['generated_instruction'].iloc[id])
        try:
            output = formatOutputCode(self.working_frame['generated_output'].iloc[id])
        except Exception as e:
            print(f'{e} at id: {idx}')

        data = {
            'instruction': instruction,
            'output': output
        }
        return data


    def return_formatted_output(self, idx: int = None, idxs: List[int] = None, rand_n: int = None):
        if idx is not None and idxs is None and rand_n is None:
            try:
                return None, self.return_data(idx= idx)
            except Exception as e:
                print(f'{e} while returning data at id: {idx}')
        
        if idxs is not None and idx is None and rand_n is None:
            output_data = []
            for id in idxs:
                try:
                    output_data.append(self.return_data(idx= id))
                except Exception as e:
                    print(f'{e} while returning data at id: {id}')
            return None, output_data
        
        if rand_n is not None and idxs is None and idx is None:
            output_data = []
            len, wid = self.working_frame.shape
            rand_rows = random.sample(range(len-1), rand_n)
            for row in rand_rows:
                try:
                    id = self.working_frame['idx'].iloc[row]
                    output_data.append(self.return_data(idx= id))    
                except Exception as e:
                    print(f'{e} while returning data at id: {idx}')
            return rand_rows, output_data

    # ADD LABEL FOR TYPE OF EVOLUTION
    def generate_mat(self, idx: int = None, idxs: List[int] = None, rand_n: int = None):
        def return_single_content_string(data_to_write):
            comment_string = "%{\n#### Instruction ####\n" + data_to_write['instruction'] + "\n%}"
            code_string = data_to_write['output']
            content_string = [comment_string, '\n', code_string]
            return content_string
        
        def write_file(filename: str = None, content_string: str = None) -> None:
            with open(filename, 'w') as f:
                f.writelines(content_string)

        if idx is not None and idxs is None and rand_n is None:
            _, data_to_write = self.return_formatted_output(idx= idx)
            mat_filename = os.path.join(self.directory_info.output_dir, 'matSample_idx_' + str(idx) + '.m')
            content_string = return_single_content_string(data_to_write)
            write_file(filename= mat_filename, content_string= content_string)

        if idxs is not None and rand_n is None and idx is None:
            _, data_to_write = self.return_formatted_output(idxs= idxs)
            for idx, datum_to_write in zip(idxs, data_to_write):
                mat_filename = os.path.join(self.directory_info.output_dir, 'matSample_idx_' + str(idx) + '.m')
                content_string = return_single_content_string(datum_to_write)
                write_file(filename= mat_filename, content_string= content_string)

        if rand_n is not None and idx is None and idxs is None:
            rand_rows, data_to_write = self.return_formatted_output(rand_n= rand_n)
            for row, datum_to_write in zip(rand_rows, data_to_write):
                id = self.working_frame['idx'].iloc[row]
                mat_filename = os.path.join(self.directory_info.output_dir, 'matSample_idx_' + str(id) + '.m')
                content_string = return_single_content_string(datum_to_write)
                write_file(filename= mat_filename, content_string= content_string)

    def return_xlsx(idxs: List[int] = None, rand_n: int = None):
        if idxs is not None and rand_n is None:
            _, data_to_write = self.return_formatted_output(idxs= idxs)
        if rand_n is not None and idxs is None:
            rand_rows, data_to_write = self.return_formatted_output(rand_n= rand_n)
