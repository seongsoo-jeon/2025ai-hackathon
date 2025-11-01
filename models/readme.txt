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
bilstm := epoch 4: valid_accuracy: 0.6267, configs: bilstm.yaml, train: train.py, test: 61.23% (dataset1(250개), dataset_2, 3, masking적용, dropout=0.5, max_len=512, bs=16)
bilstm := epoch 4: valid_accuracy: 0.6000, configs: bilstm.yaml, train: train.py, test: % (dataset1(250개), dataset_2, 3, masking적용, dropout=0.5, max_len=512, bs=2)
bilstm := epoch 6: vaild_accuracy: 0.9871, configs: yubilstm.yaml, train: yutrain.py, test: 56.08% (2500, dataset123, rm dataset1's title, bs=16)
bilstm := epoch 5: vaild_accuracy: 0.1779, configs: yubilstm.yaml, train: yutrain.py, test: 56.40% (2500, dataset123, rm dataset1's title in trainset, bs=16)
textcnnattn := epoch 7: valid_accuracy: 0.6267, configs: textcnn.yaml, train: textcnn_train.py, test:61.35% (t,v2, no mask, dropout=0.5, max_len=512, bs=16)
textcnnattn := epoch 7: valid_accuracy: 0.6267, configs: textcnn.yaml, train: textcnn_train.py, test:60.77% (t,v2, masking, dropout=0.5, max_len=1024, bs=16)
textcnnattn := epoch 8: valid_accuracy: 0.6267, configs: textcnn.yaml, train: textcnn_train.py, test:61.79% (t,v2, masking, dropout=0.5, max_len=2048, bs=16) weight decay = 0.01
textcnnattn := epoch 7: valid_accuracy: 0.6267, configs: textcnn.yaml, train: textcnn_train.py, test:62.98% (t,v2, masking, dropout=0.5, max_len=2048, bs=16, weight decay=0.02)
bilstm := epoch 5: vaild_accuracy: 0.9857, configs: yubilstm.yaml, train: yutrain.py, test: 56.96% (1024, dataset123, rm dataset1's title, bs=16, wd=0.02)
textcnnattn := epoch 7: valid_accuracy: 0.6267, configs: textcnn.yaml, train: textcnn_train.py, test:62.98% (t,v2, masking, dropout=0.5, max_len=512, bs=16, weight decay=0.02)
textcnnattn := epoch 7: valid_accuracy: 0.6267, configs: textcnn.yaml, train: textcnn_train.py, test:62.98% (t,v2, masking, dropout=0.5, max_len=2048, bs=8, weight decay=0.02)
textcnnattn := epoch 7: valid_accuracy: 0.6267, configs: textcnn.yaml, train: textcnn_train.py, test:60.61% (t,v2, masking, dropout=0.5, max_len=2500, bs=8, weight decay=0.02)
textcnnattn := epoch 7: valid_accuracy: 0.6267, configs: textcnn.yaml, train: textcnn_train.py, test:66.60% (t,v2, masking, dropout=0.5, max_len=2048, bs=4, weight decay=0.02)
textcnnattn := epoch 7: valid_accuracy: 0.6267, configs: textcnn.yaml, train: textcnn_train.py, test:60% (t,v2, masking, dropout=0.5, max_len=2048, bs=2, weight decay=0.02) emb_dim=128
textcnnattn := epoch 7: valid_accuracy: 0.6267, configs: textcnn.yaml, train: textcnn_train.py, test:% (t,v2, masking, dropout=0.5, max_len=2048, bs=4, weight decay=0.02, emb_dim=64)
bilstm := epoch 5: vaild_accuracy: 0.9857, configs: yubilstm1.yaml, train: yutrain.py, test: % (1024, dataset123, rm dataset1's title, bs=16, wd=0.02)
textcnnattn := epoch 7: valid_accuracy: 0.6267, configs: textcnn.yaml, train: textcnn_train.py, test:65.37% (t,v2, masking, dropout=0.2, max_len=2048, bs=16, weight decay=0.02)
textcnnattn := epoch 7: valid_accuracy: 0.6267, configs: textcnn.yaml, train: textcnn_train.py, test:68.42% (t,v2, masking, dropout=0.5, max_len=2048, bs=7, weight decay=0.02)
bilstmattn := epoch 9: vaild_accuracy: 0.7083, configs: bilstmat.yaml, train: yutrain.py, test: 59.46% (1024, dataset123, bs=8, wd=0.01, patience=6)

