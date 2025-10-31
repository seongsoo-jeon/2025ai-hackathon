[model name] := [early stop epoch(num)], [vaild_accuracy], [configs(config file name)], [train(train file name)], [test accuracy]

bilstm_best := epoch: 7, vaild_accuracy: ?, configs: bilstm.yami, train: train.py, test: 48.32%
yubilstm := epoch: 5, vaild_accuracy: ?, configs: yubilstm.yami, train: yutrain.py, test: 54.14% (1024)
cnnlstm := epoch: 8, valid_accuracy: 0.978, configs: cnnlstm.yaml, train: yutrain.py, test: 53.42%
bilstm := epoch 7: vaild_accuracy: 0.9774, configs: yubilstm.yaml, train: yutrain.py, test: 54.66% (2048)
bilstm := epoch 7: vaild_accuracy: 0.9771, configs: yubilstm.yaml, train: yutrain.py, test: 55.73% (2500)
bilstm := epoch 7: vaild_accuracy: 0.9771, configs: yubilstm.yaml, train: yutrain.py, test: 54.33% (512)
bilstm := epoch 6: vaild_accuracy: 0.9789, configs: yubilstm.yaml, train: yutrain.py, test: 54.45% (2500, dt=0.6)
textcnn := epoch 6: valid_accuracy: 0.9803, configs: textcnn.yaml, train: textcnn.py, test: 53.12% 
textcnn := epoch 5: vaild_accuracy: 0.9881, configs: textcnn.yaml, train: textcnn.py, test: 
bilstm := epoch 6: vaild_accuracy: 0.9792, configs: yubilstm.yaml, train: yutrain.py, test: 51.99% (2500, dataset12)
bilstm := epoch 6: vaild_accuracy: 0.9862, configs: yubilstm.yaml, train: yutrain.py, test: 55.56% (2500, dataset123, rm dataset1's title)
bilstm := epoch 6: vaild_accuracy: 1.0000, configs: bilstm.yaml, train:train.py, test:58.33% (dataset_1.csv 에 완전히 피팅)
bilstm := epoch 11: vaild_accuracy: 0.9870, configs: yubilstm.yaml, train: yutrain.py, test: % (2500, dt=0.5, wd=0.04)
bilstm := epoch 13: valid_accuracy: 0.8300, configs: bilstm.yaml, train: train.py, test: 57.95% (dataset_2, 3만 사용)
bilstm := epoch 5: vaild_accuracy: 0.9853, configs: yubilstm.yaml, train: yutrain.py, test: 55.48% (2500, dataset123, layer1, rm dataset1's title)
bilstm := epoch 7: valid_accuracy: 0.6000, configs: bilstm.yaml, train: train.py, test: 57.85% (dataset1(250개), dataset_2, 3, masking적용)
bilstm := epoch 4: valid_accuracy: 0.5800, configs: bilstm.yaml, train: train.py, test: 60.58% (dataset1(250개), dataset_2, 3, masking적용, dropout=0.5, max_len=512)
bilstm := epoch 10: valid_accuracy: 0.6800, configs: bilstm.yaml, train: train.py, test: 56.99% (dataset1(250개), dataset_2, 3, masking적용, dropout=0.5, max_len=1024)
bilstm := epoch 10: valid_accuracy: 0.5800, configs: bilstm.yaml, train: train.py, test: 60.24% (dataset1(250개), dataset_2, 3, masking적용, dropout=0.5, max_len=1024, bs=16)
bilstm := epoch 6: vaild_accuracy: 0.9871, configs: yubilstm.yaml, train: yutrain.py, test: 56.08% (2500, dataset123, rm dataset1's title, bs=16)
