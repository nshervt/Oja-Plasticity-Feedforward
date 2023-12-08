import pickle
from torch.nn.utils import _stateless

from main import MyModel
from torch.nn import functional as F

# -- properties
path = './results/2023-12-08_11-15-36_53'
dim = 28
in_channel = 1
params_list = []
n_train = 300

# -- load params
with open(f'{path}/params.data', 'rb') as f:
    for i in range(n_train):
        params_list.append(pickle.load(f))

# -- load test data
with open(f'{path}/test_data.data', 'rb') as f:
    x = pickle.load(f)
    label = pickle.load(f)

# -- load model
model = MyModel(dim, in_channel, out_dim=10)
model.add_feedback_pathways()

for params in params_list:
    # -- predict
    y, logits = _stateless.functional_call(model, params, x)

    activation = [*y, F.softmax(logits, dim=1)]

    print(y[1].shape)
    quit()






