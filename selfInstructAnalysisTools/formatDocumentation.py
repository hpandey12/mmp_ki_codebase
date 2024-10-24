import pandas


def formatCodeText(text):
    text = text.replace("*/", "*/\n")
    text = text.replace(";", ";\n")
    text = text.replace("/*", "\n/*")
    text = text.replace(" * ", "\n*")
    text = text.lstrip()
    return text

def formatDokuText(text):
    text = text.replace(r"\n\n", "\n")
    text = text.replace(r"\n", "\n")
    text = text.replace("Outputs (<name>", "\nOutputs (<name>")
    text = text.replace("Implementation", "\nImplementation")
    text = text.replace("Function Description", "\nFunction Description")
    text = text.replace("Tunable Parameters (<", "\nTunable Parameters (<")
    text = text.lstrip()
    return text

def codeOrDoku(text):
    text = text.strip()
    text = text.lstrip("\"")
    text = text.rstrip("\"")
    if text.startswith("/*"):
        return 'c', (formatCodeText(text))
       
    elif text.startswith("I"):
        return 'd', (formatDokuText(text))
    
    else:
        return None, None
        
        
with open('DokuSamps.txt', 'r') as f:
  lines =  f.readlines()

cCodeList = []
dokuList = []

###### formatted txt file ###########
with open('DokuFormatOut.txt', 'w') as o:
    for line in lines:
        if not line.isspace():
            outType, FormattedText = codeOrDoku(line)
            if not FormattedText:
                continue
            else:
                o.write(FormattedText + '\n') 
                if outType == 'c':
                    cCodeList.append(FormattedText)
                if outType == 'd':
                    dokuList.append(FormattedText)

###### generate csv file ##########
header = ['c-code', 'documentation']
filename = 'DokuOut.xlsx'
df = pandas.DataFrame((zip(cCodeList, dokuList)), columns = header)
df.to_excel(filename, index=False, startcol=0, startrow=0)