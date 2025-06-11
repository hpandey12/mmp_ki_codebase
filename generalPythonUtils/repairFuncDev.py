# Import necessary libraries
import json
import pandas
import numpy
import random
import os
import re
import sys


MATLAB_EXECUTE = '''function [] = exec(s)
    bdclose
    fileDir = '{matfileDir}';
    outFile = '{outputTextFile}';
    writeIdx = 1;
    for idx = 1:s
        fName = strcat('ModelSample_',string(idx),'.m');
        f = fullfile(fileDir, fName);
        bdclose
        try 
            run(f);
        catch ME
            msg = strcat(string(idx),',',ME.identifier,',',string(ME.message));
            if writeIdx == 1
                writelines(msg, outFile, WriteMode = 'overwrite');
                writeIdx = writeIdx+1;
            else
                writelines(msg, outFile, WriteMode = 'append');
            end
             
            %disp(msg)
        end
    end
end'''

def create_execute_mat(writeFileDir):
    if not os.path.exists(os.path.join(writeFileDir, 'exec.m')):
        with open(os.path.join(writeFileDir, 'exec.m'), 'w') as f:
            f.write(MATLAB_EXECUTE.format(matfileDir=writeFileDir, outputTextFile=os.path.join(writeFileDir, 'output.txt')))


# Function to format text by removing leading whitespace and adjusting newlines
def formatText(text):
    text = text.replace(r"\n\n", "\n")  # Replace double newlines with a single newline
    text = text.replace(r"\n", "\n")    # Replace newline characters (no real effect here)
    text = text.lstrip()                # Remove leading whitespace
    return text

# Function to convert multi-line text into a single line by replacing newlines with '\n'
def convert_to_single_line(text):
    return text.replace('\n', '\\n')

# Function to generate "try-catch" style code by replacing certain patterns and formatting text
def getTryCatchCode(text):
    text = re.sub("open_system\Wnew_system\Wmodel_name\W\W", "new_system(model_name)", text)  # Modify system opening code
    text = text.replace(r"\n\n", "\n\t")  # Replace double newlines with tabbed newlines
    text = text.replace(r"\n", "\n\t")    # Replace single newlines with tabbed newlines
    text = text.lstrip()                  # Remove leading whitespace
    return text

# Function to process dataframe rows, generate and write MATLAB (.m) files, and return a new DataFrame
def prepMatFilesandWriteDf(df, fileDir):
    len, wid = df.shape  # Get number of rows and columns from DataFrame
    rows = range(0, len-1)  # Iterate through all rows except the last one
    idx = 1  # Initialize index counter for naming files
    instruction = []  # List to store formatted instructions
    mCode = []  # List to store formatted MATLAB code
    if not os.path.exists(fileDir):
        os.makedirs(fileDir)
    # Loop through each row in the DataFrame
    for row in rows:
        # Format instruction and code, and store them in lists
        commentString = formatText(df['generated_instruction'].loc[row])
        instruction.append(commentString)
        commentString = "%{ \n" + commentString + "\n%}"  # Wrap comment in MATLAB comment syntax
        codeString = formatText(df['generated_output'].loc[row])
        mCode.append(codeString)

        # Prepare MATLAB code for try-catch formatting and write to a .m file
        matCodeString = getTryCatchCode(df['generated_output'].loc[row])
        matFileName = os.path.join(fileDir, "ModelSample_" + str(idx) + ".m")  # Generate filename
        contentString = [commentString, "\n", matCodeString]  # Combine comment and code
        with open(matFileName, 'w') as f:
            f.writelines(contentString)  # Write content to the file

        idx += 1  # Increment index for next file

    # Create a new DataFrame with the processed instructions and MATLAB code
    header = ['Instruction', 'm-Code']
    writeDf = pandas.DataFrame((zip(instruction, mCode)), columns=header)
    return writeDf

# Function to repair faulty design by identifying and correcting errors based on an error DataFrame (errDf)
def repairFD(df, errDf):
    # Initialize counters for different types of errors
    errCountMinMax = 0
    errCountRelLog = 0
    errCountProd = 0
    errCountConstat = 0
    errParamRelLogic = 0
    errSwitchCrit = 0
    errBlockCantAdd = 0
    badIndex = []  # List to track rows with irreparable errors

    # Identify rows with invalid block specifications (e.g., Min/Max blocks)
    invBlockArr = errDf[errDf['ident'].str.contains('InvBlockSpecifier')].to_numpy()
    for invBlock in invBlockArr:
        errLoc = int(invBlock[0]) - 1  # Determine error location based on error DataFrame

        # Error related to 'Minimum' block, modify it to 'MinMax'
        if re.search('Minimum', invBlock[2]):
            testText = df['output'].loc[errLoc]
            newTest = formatText(testText).splitlines()
            for i, line in enumerate(newTest):
                if re.search('Minimum', line):
                    line = re.sub('Minimum', 'MinMax', line).split(r')')[0]  # Modify 'Minimum' block reference
                    line += ", 'Inputs', '2');"  # Append extra input information
                    newTest[i] = line
                    errCountMinMax += 1  # Increment error counter
            testText = '\n'.join(newTest)
            df['output'].loc[errLoc] = testText

        # Error related to 'Maximum' block, modify it to 'MinMax'
        elif re.search('Maximum', invBlock[2]):
            testText = df['output'].loc[errLoc]
            newTest = formatText(testText).splitlines()
            for i, line in enumerate(newTest):
                if re.search('Maximum', line):
                    line = re.sub('Maximum', 'MinMax', line).split(r')')[0]  # Modify 'Maximum' block reference
                    line += ", 'Function', 'max', 'Inputs', '2');"  # Append extra information
                    newTest[i] = line
                    errCountMinMax += 1
            testText = '\n'.join(newTest)
            df['output'].loc[errLoc] = testText

        # Error related to 'Relational Operator', fix its block reference
        elif re.search('Relational Operator', invBlock[2]):
            testText = df['output'].loc[errLoc]
            newTest = formatText(testText).splitlines()
            for i, line in enumerate(newTest):
                if re.search('Math Operations/Relational Operator', line):
                    line = re.sub('Math Operations/Relational Operator', 'Logic and Bit Operations/Relational Operator', line)  # Correct path
                    newTest[i] = line
                    errCountRelLog += 1
            testText = '\n'.join(newTest)
            df['output'].loc[errLoc] = testText

        # Error related to 'Logical Operator', correct its path
        elif re.search('Logical Operator', invBlock[2]):
            testText = df['output'].loc[errLoc]
            newTest = formatText(testText).splitlines()
            for i, line in enumerate(newTest):
                if re.search('Math Operations/Logical Operator', line):
                    line = re.sub('Math Operations/Logical Operator', 'Logic and Bit Operations/Logical Operator', line)  # Correct path
                    newTest[i] = line
                    errCountRelLog += 1
            testText = '\n'.join(newTest)
            df['output'].loc[errLoc] = testText

        # Error related to 'Multiply' block, modify to 'Product'
        elif re.search('Multiply', invBlock[2]):
            testText = df['output'].loc[errLoc]
            newTest = formatText(testText).splitlines()
            for i, line in enumerate(newTest):
                if re.search('Multiply', line):
                    line = re.sub('Multiply', 'Product', line)  # Modify block name to 'Product'
                    newTest[i] = line
                    errCountProd += 1
            testText = '\n'.join(newTest)
            df['output'].loc[errLoc] = testText

        # Error related to 'Constant' block, fix its name
        elif re.search('Constant', invBlock[2]):
            testText = df['output'].loc[errLoc]
            newTest = formatText(testText).splitlines()
            for i, line in enumerate(newTest):
                if re.search(r"(?<=simulink\/)(\S+\s\S+)(',)", line):
                    check = re.findall(r"(?<=simulink\/)(\S+\s\S+)(',)", line, re.M)
                    line = re.sub(check[0][0].strip(), 'Sources/Constant', line)  # Change block reference to 'Sources/Constant'
                    newTest[i] = line
                    errCountConstat += 1
            testText = '\n'.join(newTest)
            df['output'].loc[errLoc] = testText

        # Further cases handling 'Math Operations' for Min/Max blocks, relational operators, logical operations, etc.
        # These blocks update block names and connections based on common errors in Simulink model output.

    # Return the modified DataFrame, error counts, and any unresolved indices
    totalErrArr = [errCountMinMax, errCountRelLog, errCountProd, errCountConstat, errParamRelLogic, errSwitchCrit, errBlockCantAdd]
    return df, totalErrArr, badIndex
