%Create a new Simulink Model
model_name = 'PwrSteerOn';
open_system(new_system(model_name));
%Add Blocks
add_block('simulink/Sources/In1', [model_name '/bStandStill']);
add_block('simulink/Sources/In1', [model_name '/bDrvRdy']);
add_block('simulink/Sinks/Out1', [model_name '/bPwrSteerOn']);
%Add Operators
add_block('simulink/Logic and Bit Operations/Logical Operator', [model_name '/OR1'], 'Operator', 'OR');
add_block('simulink/Logic and Bit Operations/Logical Operator', [model_name '/NOT1'], 'Operator', 'NOT');
%Add Lines
add_line(model_name, 'bStandStill/1', 'NOT1/1');
add_line(model_name, 'NOT1/1', 'OR1/1');
add_line(model_name, 'bDrvRdy/1', 'OR1/2');
add_line(model_name, 'OR1/1', 'bPwrSteerOn/1');
%Arrange System
Simulink.BlockDiagram.arrangeSystem(model_name);