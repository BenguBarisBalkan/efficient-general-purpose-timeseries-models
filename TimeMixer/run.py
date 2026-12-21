import argparse
import torch

from exp.exp_anomaly_detection import Exp_Anomaly_Detection
from exp.exp_classification import Exp_Classification
from exp.exp_imputation import Exp_Imputation
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from exp.exp_short_term_forecasting import Exp_Short_Term_Forecast
import random
import numpy as np

fix_seed = 2021
random.seed(fix_seed)
torch.manual_seed(fix_seed)
np.random.seed(fix_seed)

parser = argparse.ArgumentParser(description='TimeMixer')

# basic config
parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                    help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
parser.add_argument('--model', type=str, required=True, default='Autoformer',
                    help='model name, options: [Autoformer, Transformer, TimesNet]')

# data loader
parser.add_argument('--data', type=str, required=True, default='ETTm1', help='dataset type')
parser.add_argument('--root_path', type=str, default='./data/ETT/', help='root path of the data file')
parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
parser.add_argument('--features', type=str, default='M',
                    help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
parser.add_argument('--freq', type=str, default='h',
                    help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly, ms:milliseconds], you can also use more detailed freq like 15min or 3h')
parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

# forecasting task
parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
parser.add_argument('--label_len', type=int, default=48, help='start token length')
parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)

# model define
parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
parser.add_argument('--c_out', type=int, default=7, help='output size')
parser.add_argument('--d_model', type=int, default=16, help='dimension of model')
parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
parser.add_argument('--d_ff', type=int, default=32, help='dimension of fcn')
parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
parser.add_argument('--factor', type=int, default=1, help='attn factor')
parser.add_argument('--distil', action='store_false',
                    help='whether to use distilling in encoder, using this argument means not using distilling',
                    default=True)
parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
parser.add_argument('--embed', type=str, default='timeF',
                    help='time features encoding, options:[timeF, fixed, learned]')
parser.add_argument('--activation', type=str, default='gelu', help='activation')
parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')
parser.add_argument('--channel_independence', type=int, default=1,
                    help='0: channel dependence 1: channel independence for FreTS model')
parser.add_argument('--decomp_method', type=str, default='moving_avg',
                    help='method of series decompsition, only support moving_avg or dft_decomp')
parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize; True 1 False 0')
parser.add_argument('--down_sampling_layers', type=int, default=0, help='num of down sampling layers')
parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
parser.add_argument('--down_sampling_method', type=str, default='avg',
                    help='down sampling method, only support avg, max, conv')
parser.add_argument('--use_future_temporal_feature', type=int, default=0,
                    help='whether to use future_temporal_feature; True 1 False 0')

# imputation task
parser.add_argument('--mask_rate', type=float, default=0.125, help='mask ratio')

# anomaly detection task
parser.add_argument('--anomaly_ratio', type=float, default=0.25, help='prior anomaly ratio (%)')

# optimization
parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
parser.add_argument('--itr', type=int, default=1, help='experiments times')
parser.add_argument('--train_epochs', type=int, default=100, help='train epochs')
parser.add_argument('--batch_size', type=int, default=16, help='batch size of train input data')
parser.add_argument('--patience', type=int, default=15, help='early stopping patience')
parser.add_argument('--learning_rate', type=float, default=0.001, help='optimizer learning rate')
parser.add_argument('--des', type=str, default='test', help='exp description')
parser.add_argument('--loss', type=str, default='MSE', help='loss function')
parser.add_argument('--drop_last', type=bool, default=True, help='drop last')
parser.add_argument('--lradj', type=str, default='TST', help='adjust learning rate')
parser.add_argument('--pct_start', type=float, default=0.2, help='pct_start')
parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)
parser.add_argument('--comment', type=str, default='none', help='com')

# GPU
parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
parser.add_argument('--gpu', type=int, default=0, help='gpu')
parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
parser.add_argument('--devices', type=str, default='0,1', help='device ids of multile gpus')

# de-stationary projector params
parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                    help='hidden layer dimensions of projector (List)')
parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

# SparseTSF params (only read by --model SparseTSF; additive, other models ignore them)
parser.add_argument('--period_len', type=int, default=24, help='SparseTSF period length (must divide seq_len and pred_len)')
parser.add_argument('--model_type', type=str, default='linear', help='SparseTSF variant: linear (<1k params) or mlp')

# SparseTSFPlus units (only read by --model SparseTSFPlus; additive, other models ignore
# them). EVERY default below reproduces stock SparseTSF, so all-units-off is identical to
# --model SparseTSF and none of the published numbers are affected.
parser.add_argument('--stsf_revin', type=int, default=0,
                    help='0 mean-only (SparseTSF) | 1 mean+std RevIN | 2 subtract_last+std')
parser.add_argument('--stsf_revin_affine', type=int, default=0,
                    help='learnable RevIN affine; costs 2*enc_in and breaks enc_in-free counts')
parser.add_argument('--stsf_phase_mix', type=str, default='off',
                    help='intra-period (phase-axis) mixing: off | linear | conv')
parser.add_argument('--stsf_phase_rank', type=int, default=0,
                    help='0 = full period_len^2, >0 = low-rank phase mixing')
parser.add_argument('--stsf_phase_kernel', type=int, default=3,
                    help='kernel for --stsf_phase_mix conv (forced odd)')
parser.add_argument('--stsf_phase_gate', type=int, default=0,
                    help='1 = zero-initialised scalar gate on phase mixing (ReZero, +1 param)')
parser.add_argument('--stsf_phase_complete', type=int, default=0,
                    help='1 = phase mixing only on complete inputs (imputation: refinement pass only)')
parser.add_argument('--stsf_phase_mask', type=int, default=0,
                    help='1 = mask-aware phase mixing on inputs with missing values (0 params)')
parser.add_argument('--stsf_periods', type=str, default='',
                    help='extra comma-separated periods for the multi-period ensemble, e.g. "8,24"')
parser.add_argument('--stsf_decomp', type=str, default='off',
                    help='trend/season split: off | free (0 params) | linear')
parser.add_argument('--stsf_decomp_kernel', type=int, default=25,
                    help='moving_avg kernel for --stsf_decomp (forced odd)')
parser.add_argument('--stsf_channel_mix', type=str, default='off',
                    help='forecasting channel context, gated: off | mean | corr')
parser.add_argument('--stsf_pad_fold', type=int, default=0,
                    help='1 to allow period_len not dividing seq_len/pred_len (phase-aligned pad)')
parser.add_argument('--stsf_linear_bias', type=int, default=0,
                    help='bias on the cross-period linear')
parser.add_argument('--stsf_mask_conv', type=int, default=0,
                    help='imputation: partial-conv renormalisation + observed passthrough')
parser.add_argument('--stsf_diag_mask', type=int, default=0,
                    help='reconstruction: leave-one-out (zero the cross-period diagonal)')
parser.add_argument('--stsf_impute_passes', type=int, default=1,
                    help='2 = weight-shared refinement pass (0 extra parameters)')
parser.add_argument('--stsf_refine_gate', type=int, default=0,
                    help='1 = zero-initialised scalar gate on each refinement pass (+1 param each)')
parser.add_argument('--stsf_cls_head', type=str, default='flat',
                    help='classification head: flat (current) | flat_fixed | stats | segpool')
parser.add_argument('--stsf_cls_segments', type=int, default=8,
                    help='segpool head: number of time segments to mean-pool into')

# few-shot forecasting: keep only this %% of the TRAIN split (100 = normal full-data training).
# Only read by the ETT/Custom loaders, and only passed through when < 100, so default runs are
# byte-for-byte unaffected.
parser.add_argument('--percent', type=int, default=100,
                    help='percent of training data to use (few-shot); 100 = all')

# forecasting test(): accumulate the metrics batch by batch instead of materialising every
# prediction (opt-in; off by default so existing runs are unaffected). Needed where the full
# prediction tensor exceeds RAM, e.g. Electricity at pred_len=720 or Traffic at 336/720.
parser.add_argument('--stream_metrics', type=int, default=0,
                    help='1 to compute test metrics batch by batch (low memory)')

# classification learning rate: upstream's loop builds a OneCycleLR schedule but never advances it.
# Building it sets the rate to learning_rate / 25 (its div_factor), and the every-5-epochs
# adjustment re-applies that value, so the rate stays at learning_rate / 25 for the whole run.
# 'onecycle' advances the schedule once per batch, as the other task loops do under lradj TST.
# Opt-in: the default keeps every existing classification run reproducible.
parser.add_argument('--cls_lr_schedule', type=str, default='upstream', choices=['upstream', 'onecycle'],
                    help="classification only: 'upstream' (schedule never advanced) or 'onecycle'")

# seed repeats: every existing run used the fixed seed above. Another value re-seeds after
# parsing; the default leaves the RNG exactly as seeded at import, so existing runs are unaffected.
parser.add_argument('--seed', type=int, default=fix_seed,
                    help='random seed (2021 = the seed of every existing run)')

# energy / carbon tracking (opt-in; off by default so normal runs are unaffected)
parser.add_argument('--track_emissions', type=int, default=0,
                    help='1 to measure energy/CO2 of train+test with codecarbon')
parser.add_argument('--emissions_output_dir', type=str, default='.',
                    help='directory for the codecarbon output csv')
parser.add_argument('--emissions_file', type=str, default='emissions.csv',
                    help='codecarbon output csv filename')

if __name__ == '__main__':
    args = parser.parse_args()
    if args.seed != fix_seed:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    print('Args in experiment:')
    print(args)

    if args.task_name == 'long_term_forecast':
        Exp = Exp_Long_Term_Forecast
    elif args.task_name == 'short_term_forecast':
        Exp = Exp_Short_Term_Forecast
    elif args.task_name == 'imputation':
        Exp = Exp_Imputation
    elif args.task_name == 'anomaly_detection':
        Exp = Exp_Anomaly_Detection
    elif args.task_name == 'classification':
        Exp = Exp_Classification
    else:
        Exp = Exp_Long_Term_Forecast

    if args.is_training:
        for ii in range(args.itr):
            # setting record of experiments
            setting = '{}_{}_{}_{}_{}_sl{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
                args.task_name,
                args.model_id,
                args.comment,
                args.model,
                args.data,
                args.seq_len,
                args.pred_len,
                args.d_model,
                args.n_heads,
                args.e_layers,
                args.d_layers,
                args.d_ff,
                args.factor,
                args.embed,
                args.distil,
                args.des, ii)

            exp = Exp(args)  # set experiments

            # Optional energy/CO2 measurement around train+test. codecarbon is imported
            # lazily so it is only a dependency when --track_emissions is actually used.
            tracker = None
            if args.track_emissions:
                from codecarbon import EmissionsTracker
                tracker = EmissionsTracker(
                    project_name=setting,
                    output_dir=args.emissions_output_dir,
                    output_file=args.emissions_file,
                    save_to_file=True,
                    log_level='error',
                )
                tracker.start()

            try:
                print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
                exp.train(setting)

                print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
                exp.test(setting)
            finally:
                if tracker is not None:
                    emissions_kg = tracker.stop()
                    # printed so the runner can parse it straight from the log
                    print('emissions_kg:{}'.format(emissions_kg))

            torch.cuda.empty_cache()
    else:
        ii = 0
        setting = '{}_{}_{}_{}_{}_sl{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
            args.task_name,
            args.model_id,
            args.comment, 
            args.model,
            args.data,
            args.seq_len,
            args.pred_len,
            args.d_model,
            args.n_heads,
            args.e_layers,
            args.d_layers,
            args.d_ff,
            args.factor,
            args.embed,
            args.distil,
            args.des, ii)

        exp = Exp(args)  # set experiments
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        torch.cuda.empty_cache()
