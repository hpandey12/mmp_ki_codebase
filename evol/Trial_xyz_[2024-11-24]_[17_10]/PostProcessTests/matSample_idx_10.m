%{
#### Instruction ####
the system shall always satisfy the condition that if ((tEngOut)-(tAmb)>=(tThdEng_C)) then (stEngOverHeat) is activated, ensuring that the temperature differential between the engine output and ambient temperature meets or exceeds the defined threshold for overheating scenarios. Additionally, if (bEngStartEna_C) the system shall always satisfy that if ((stEngMode)==(stEngModeNorm_C)) then stEngStart = stEngMode; otherwise, stEngStart shall equal stEngModeDef_C.
%}
% Create a new Simulink Model
model_name = 'EngOverHeatSys';
open_system(new_system(model_name));

% Add Blocks
add_block('simulink/Sources/In1', [model_name '/tEngOut']);
add_block('simulink/Sources/In1', [model_name '/tAmb']);
add_block('simulink/Sources/Constant', [model_name '/tThdEng_C'], 'Value', '10');
add_block('simulink/Sources/In1', [model_name '/stEngMode']);
add_block('simulink/Sources/Constant', [model_name '/stEngModeNorm_C'], 'Value', '1');
add_block('simulink/Sources/Constant', [model_name '/stEngModeDef_C'], 'Value', '0');
add_block('simulink/Sources/In1', [model_name '/bEngStartEna_C']);
add_block('simulink/Sinks/Out1', [model_name '/stEngOverHeat']);
add_block('simulink/Sinks/Out1', [model_name '/stEngStart']);

% Add Operators
add_block('simulink/Logic and Bit Operations/Relational Operator', [model_name '/RelationalOp1'], 'Operator', '>=');
add_block('simulink/Signal Routing/Switch', [model_name '/Switch1']);
add_block('simulink/Signal Routing/Switch', [model_name '/Switch2']);
add_block('simulink/Logic and Bit Operations/Logical Operator', [model_name '/AND1'], 'Operator', 'AND');

% Add Lines for Overheat Condition
add_line(model_name, 'tEngOut/1', 'RelationalOp1/1');
add_line(model_name, 'tAmb/1', 'RelationalOp1/2');
add_line(model_name, 'RelationalOp1/1', 'stEngOverHeat/1');

% Add Lines for Engine Start Condition
add_line(model_name, 'bEngStartEna_C/1', 'Switch1/2');
add_line(model_name, 'stEngMode/1', 'Switch1/1');
add_line(model_name, 'stEngModeNorm_C/1', 'Switch1/2');
add_line(model_name, 'Switch1/1', 'Switch2/3');
add_line(model_name, 'stEngModeDef_C/1', 'Switch2/1');
add_line(model_name, 'Switch2/1', 'stEngStart/1');

% Arrange the blocks
Simulink.BlockDiagram.arrangeSystem