#### CREATE DIRECTORY FOR EXPERIMENT #####
import os
import shutil
import  jpype     
import  asposecells
import pandas
import numpy
from datetime import datetime

###### CONVERT TO SINGLE LINE AND STUFF
def convert_to_single_line(text):
    return text.replace('\n', '\\n')

def convXLSX2JSONL(filename):    
    #Shuffle seed tasks
    df = pandas.read_excel(filename, names = ['instruction', 'output'])
    df['instruction'] = df['instruction'].apply(convert_to_single_line)
    df['output'] = df['output'].apply(convert_to_single_line)
    df = df.sample(frac=1)
    df.to_excel(filename, index=False, startcol=0, startrow=0)
    
    # Convert excel to json
    jpype.startJVM() 
    from asposecells.api import Workbook
    workbook = Workbook(filename)
    workbook.save("seed_tasks.json")
    jpype.shutdownJVM()

    # Convert json to jsonl
    import json
    JSON_file= json.load(open('seed_tasks.json'))
    with open('seed_tasks.jsonl', 'w') as outfile:
        for entry in JSON_file:
            json.dump(entry, outfile)
            outfile.write('\n')

###### %%% THIS CAN BE CHANGED AS PARAMETERS FOR SAVING TO CALL AS FILE.PY
def getOutDir():
    today = str(datetime.now().strftime('[%Y-%m-%d]_[%H_%M]'))
    typeOfInstructTrial = input("Enter type of trial: Documentation - 1, Unit Tests - 2, Function Development - 3 ")
    if typeOfInstructTrial == "1":
        typeOfInstructTrial = "Documentation"
    elif typeOfInstructTrial == "2":
        typeOfInstructTrial = "UnitTests"
    elif typeOfInstructTrial == "3":
        typeOfInstructTrial = "FuncDev"
#### ELSE THROW ERROR

    instructExperimentName = typeOfInstructTrial + "_" + today
    outdir = os.path.join(os.getcwd(), "Trial_" + instructExperimentName)
    
#### IF DIR EXISTS IT WILL GET OVERWRITTEN ###
    if not os.path.exists(outdir):
        os.makedirs(outdir)
    else:
        shutil.rmtree(outdir)
        os.makedirs(outdir)

    shutil.copy2("prompt.txt", os.path.join(outdir, instructExperimentName + "_prompt.txt"))
    shutil.copy2("seed_tasks.xlsx", os.path.join(outdir, instructExperimentName + "_seed_tasks.xlsx"))
    shutil.copy2("seed_tasks.json", os.path.join(outdir, instructExperimentName + "_seed_tasks.json"))
    shutil.copy2("seed_tasks.jsonl", os.path.join(outdir, instructExperimentName + "_seed_tasks.jsonl"))

    return outdir 



