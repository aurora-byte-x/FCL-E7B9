import os 
import argparse
import time
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import warnings
warnings.filterwarnings("ignore")
from utils import setup_seed, DataManager
from methods import get_learner
def args_parser():
    parser = argparse.ArgumentParser(description='benchmark for federated continual learning')
    # General settings
    parser.add_argument('--save_dir', type=str, default="outputs", help='save data')
    parser.add_argument('--seed', type=int, default=2025, help='random seed')
    parser.add_argument('--g_sigma', type=float, default=0, help='sigma of updata g dp')
    parser.add_argument('--classifer_dp', type=float, default=0, help='dp add to classifer')
    parser.add_argument('--dataset', type=str, default="cifar100", help='which dataset')
    parser.add_argument('--tasks', type=int, default=10, help='num of tasks')
    parser.add_argument('--method', type=str, default="ours_cifar", help='choose a learner')
    parser.add_argument('--com_round', type=int, default=40, help='communication rounds')
    parser.add_argument('--num_users', type=int, default=5, help='num of clients')
    parser.add_argument('--local_bs', type=int, default=128, help='local batch size')
    parser.add_argument('--local_ep', type=int, default=5, help='local training epochs')
    parser.add_argument('--beta', type=float, default=0.5, help='control the degree of label skew')

    

    # Diffusion
    parser.add_argument('--typ', type=str, default='diff', help='diff or none')
    parser.add_argument('--g_local_bs', type=int, default=12, help='gen train bs')
    parser.add_argument('--g_local_steps', type=int, default=50, help='gen train steps')
    parser.add_argument('--com_round_gen', type=int, default=10, help='gen train communication rounds')
    parser.add_argument('--n_iter', type=int, default=4, help='500/50 * niter generation samples')
    
    #cifar
    parser.add_argument('--config', type=str, default="ldm/ldm_dddr.yaml", help='config of diffusion')
    parser.add_argument('--ldm_ckpt', type=str, default="models/ldm/text2img-large/model.ckpt", help='checkpoint path of latent diffusion model')
    
    args = parser.parse_args()
    return args


args = args_parser()
args.num_class = 100
args.init_cls = int(args.num_class / args.tasks)
args.increment = args.init_cls
args.exp_name = f"beta_{args.beta}_tasks_{args.tasks}_seed_{args.seed}_users_{args.num_users}_g_{args.com_round_gen}_{args.g_local_steps}_{args.n_iter}"
args.save_dir = os.path.join(args.save_dir, args.method, args.dataset, args.exp_name)
args = vars(args)
setup_seed(args["seed"])
data_manager = DataManager(
    args["dataset"],
    False,
    args["seed"],
    args["init_cls"],
    args["increment"],
)


os.makedirs(args['save_dir'], exist_ok=True)
log_filename = os.path.join(args['save_dir'], f"args.txt")
with open(log_filename, "w") as f:
    for arg in args:
        print(arg,'  ',args[arg])
        f.write(f"{arg}  {args[arg]}\n")

learner = get_learner(args["method"],args)

for i in range(3):
    learner.debug_only_diffusion_(data_manager)
    learner.CL_after_task()