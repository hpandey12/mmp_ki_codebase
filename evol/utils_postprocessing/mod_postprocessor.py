import dataclasses 

@dataclasses.dataclass
class DirectoryInfo(object):
    input_dir: str = None
    json_name: str = None
    output_dir: str = None

class postProcessor():
    def __init__(self, directory_info: DirectoryInfo = None) -> None:
        self.directory_info = directory_info
    
    def format_output(self, idx: int = None):
        pass

    def return_formatted_output(self, idx, idxs, rand_n):
        pass

    def return_mat(idx, idxs, random):
        pass

    def return_xlsx(idxs, random):
        pass

