[model name] := [early stop epoch(num)], [vaild_accuracy], [configs(config file name)], [train(train file name)], [test accuracy]

bilstm_best := epoch: 7, vaild_accuracy: ?, configs: bilstm.yami, train: train.py, test: 48.32%
yubilstm := epoch: 5, vaild_accuracy: ?, configs: yubilstm.yami, train: yutrain.py, test: 54.14% (1024)
cnnlstm := epoch: 8, valid_accuracy: 0.978, configs: cnnlstm.yaml, train: yutrain.py, test: 53.42%
bilstm := epoch 7: vaild_accuracy: 0.9774, configs: yubilstm.yaml, train: yutrain.py, test: 54.66% (2048)
bilstm := epoch 7: vaild_accuracy: 0.9771, configs: yubilstm.yaml, train: yutrain.py, test: 55.73% (2500)
bilstm := epoch 7: vaild_accuracy: 0.9771, configs: yubilstm.yaml, train: yutrain.py, test: 54.33% (512)
bilstm := epoch 6: vaild_accuracy: 0.9789, configs: yubilstm.yaml, train: yutrain.py, test: 54.45% (2500, dt=0.6)
