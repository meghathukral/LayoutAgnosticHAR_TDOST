import socket
from functools import partial
from ray import tune, train
from ray.tune.search.basic_variant import BasicVariantGenerator

from arguments import parse_args
from utils import set_all_seeds
from evaluate_with_classifier  import  evaluate_with_classifier_zs

# ------------------------------------------------------------------------------
if __name__ == '__main__':
    # Loading the arguments necessary
    args = parse_args()
    set_all_seeds(args.random_seed)
    print(args)

   
    # adding an exp name for easy access
    args.notes = ''

    hostname = socket.gethostname()
    args.hostname = hostname

    param_space = {

        # "classifier_lr": tune.choice([1e-3, 1e-4, 5e-4]),
        # "classifier_wd": tune.choice([0.0, 1e-4, 1e-5]),
       
        "classifier_batch_size": 64,

        
        # "embedding_type":tune.grid_search([ "tdost_basic", "tdost_temporal", "tdost_llm", "tdost_llm_temporal"]),
        
        "embedding_type":tune.grid_search([ "tdost_llm"]),
     
    

        "dataset": tune.grid_search(["aruba","milan", "cairo","kyoto7"]),
        "pre_dataset": tune.grid_search(["aruba","milan", "cairo","kyoto7"]),
        # "dataset": tune.grid_search(["orange"]),
        
        "fold": tune.grid_search([1]),
        # "sentence_encoder_name": tune.grid_search([ 'all-distilroberta-v1','sentence-t5-base']),
        # "method":tune.grid_search([ 'naive', 'finetuning']),
        # "sentence_encoder_name": tune.grid_search([ 'all-distilroberta-v1']),
        # "classifier_model": tune.grid_search([ 'bilstm']),
        
        # "sentence_encoder_name": tune.grid_search([ 'all-distilroberta-v1', 'sentence-t5-base']),
        "method":tune.grid_search([ 'naive']),
        # "classifier_model": tune.grid_search([ 'bilstm' , 'convlstm']),



        "exp_name": tune.sample_from(
            lambda spec: '{}'.format('metric')),
        
        # "random_seed":tune.grid_search([42, 7, 20]),
        # "shots":tune.grid_search([20, 40])
        
    }

    tuner = tune.Tuner(
        tune.with_resources(
            partial(evaluate_with_classifier_zs, args=args),
            resources={"cpu": 8, "gpu": 0.5}
        ),
        tune_config=tune.TuneConfig(
            search_alg=BasicVariantGenerator(constant_grid_search=True),
            num_samples=1
        ),
        run_config=train.RunConfig(
            local_dir="./layout_agnostic_har/ray_results"
        ),
        param_space=param_space,
    )

    results = tuner.fit()

    print('---------Training complete!---------')
