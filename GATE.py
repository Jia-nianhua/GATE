import torch
import torch.nn as nn
import numpy as np
import argparse
import json
from pathlib import Path
from sklearn.model_selection import ParameterGrid
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
import pandas as pd


def prepare_training_features(df, max_zero_ratio=0.8):
    zero_ratio = (df == 0).sum(axis=0) / df.shape[0]
    filtered = df.loc[:, zero_ratio < max_zero_ratio]
    return filtered, filtered.columns.tolist()


def prepare_prediction_features(df, gene_names):
    return df.reindex(columns=list(gene_names), fill_value=0)


def load_torch_checkpoint(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def copy_state_dict(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

class GATE(nn.Module):

    def __init__(self, input_size, hidden_size, output_dim, kernel_size,
                 hidden_dropout_prob,
                 gate_dropout_prob,
                 num_channels,
                 norm_type='instance'):
        super(GATE, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_channels = num_channels
        self.norm_type = norm_type
        
        self.cnn = nn.Conv1d(1, num_channels, kernel_size=kernel_size, stride=1, padding=(kernel_size - 1) // 2)
        
        if norm_type == 'batch':
            self.cnn_norm = nn.BatchNorm1d(num_channels)
        elif norm_type == 'group':
            num_groups = min(2, num_channels)
            self.cnn_norm = nn.GroupNorm(num_groups=num_groups, num_channels=num_channels)
        elif norm_type == 'layer':
            self.cnn_norm = nn.GroupNorm(num_groups=1, num_channels=num_channels)
        elif norm_type == 'instance':
            self.cnn_norm = nn.InstanceNorm1d(num_channels, affine=True)
        else:
            self.cnn_norm = nn.Identity()
        
        self.activation = nn.GELU()
        
        self.channel_fusion = nn.Conv1d(num_channels, 1, kernel_size=1)
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(num_channels, max(1, num_channels // 2), 1),
            nn.ReLU(),
            nn.Conv1d(max(1, num_channels // 2), num_channels, 1),
            nn.Sigmoid()
        )
        
        self.path_gate = nn.Linear(input_size, hidden_size)
        self.path_feature = nn.Linear(input_size, hidden_size)

        self.expand_layer = nn.Linear(hidden_size, input_size)

        self.gate_dropout = nn.Dropout(gate_dropout_prob)
        self.feature_dropout = nn.Dropout(hidden_dropout_prob)

        self.layer_norm = nn.LayerNorm(input_size, eps=1e-12)
        self.output_projection = nn.Linear(input_size, output_dim)
        self.relu = nn.ReLU()

    def forward(self, input_tensor, return_gate_weights=False, return_attention_maps=False):
        input_expanded = input_tensor.unsqueeze(1)
        multi_channel_features = self.cnn(input_expanded)

        multi_channel_features = self.cnn_norm(multi_channel_features)
        multi_channel_features = self.activation(multi_channel_features)

        channel_weights = self.channel_attention(multi_channel_features)
        weighted_features = multi_channel_features * channel_weights

        cnn_output = self.channel_fusion(weighted_features).squeeze(1)

        feature_stream = self.path_feature(cnn_output)
        gate_signal = self.path_gate(cnn_output)
        selective_gate = torch.sigmoid(gate_signal)
        selective_gate = self.gate_dropout(selective_gate)
        gated_feature = feature_stream * selective_gate

        expanded_features = self.expand_layer(gated_feature)
        expanded_features = self.feature_dropout(expanded_features)

        residual_input = expanded_features + cnn_output

        residual_output = self.layer_norm(residual_input)

        activated_output = self.relu(residual_output)
        final_output = self.output_projection(activated_output)

        if return_attention_maps and return_gate_weights:
            return final_output, selective_gate, channel_weights
        elif return_gate_weights:
            return final_output, selective_gate
        elif return_attention_maps:
            return final_output, channel_weights
        else:
            return final_output


class EarlyStopping:
    def __init__(self, patience=10, delta=0):
        self.patience = patience
        self.delta = delta
        self.best_score = None
        self.counter = 0
        self.early_stop = False

    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0


def pearson_score(predictions, targets):
    predictions = np.asarray(predictions).reshape(-1)
    targets = np.asarray(targets).reshape(-1)
    if np.std(targets) == 0 or np.std(predictions) == 0:
        return 0.0
    return float(np.corrcoef(predictions, targets)[0, 1])


def fit_preprocessing(data):
    # Learn both the gene filter and scaler exclusively from training samples.
    mask = np.mean(data == 0, axis=0) < 0.8
    if mask.sum() < 2:
        raise ValueError('At least two genes must survive training-fold filtering.')
    scaler = StandardScaler().fit(data[:, mask])
    return mask, scaler


def make_loader(data, label, batch_size, device, shuffle=False):
    return DataLoader(TensorDataset(
        torch.as_tensor(data, dtype=torch.float32, device=device),
        torch.as_tensor(label, dtype=torch.float32, device=device).reshape(-1, 1),
    ), batch_size=batch_size, shuffle=shuffle)


def make_model(input_size, params, device, seed):
    torch.manual_seed(seed)
    return GATE(input_size=input_size, output_dim=1, **{
        key: params[key] for key in (
            'hidden_size', 'kernel_size', 'hidden_dropout_prob',
            'gate_dropout_prob', 'num_channels', 'norm_type')
    }).to(device)


def train_epoch(model, loader, optimizer, lambda_l1):
    model.train()
    losses = []
    for x_batch, y_batch in loader:
        optimizer.zero_grad()
        predictions, gates = model(x_batch, return_gate_weights=True)
        loss = nn.functional.mse_loss(predictions, y_batch) + lambda_l1 * gates.abs().sum()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def evaluate(model, loader):
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            predictions.extend(model(x_batch).cpu().numpy().reshape(-1))
            targets.extend(y_batch.cpu().numpy().reshape(-1))
    return pearson_score(predictions, targets)


def select_parameters(data, label, candidates, max_epochs, patience, device, seed):
    """Select configuration and epoch by mean PCC on three inner validation folds.

    All candidates use identical splits and initialization seeds. Early stopping
    monitors the mean validation curve; the outer test fold is never passed here.
    Learning rates stay fixed so refits reproduce the selected training schedule.
    """
    splits = list(KFold(n_splits=3, shuffle=True, random_state=seed).split(data))
    best = None
    for params in candidates:
        states = []
        for fold, (train_idx, val_idx) in enumerate(splits):
            mask, scaler = fit_preprocessing(data[train_idx])
            train_loader = make_loader(scaler.transform(data[train_idx][:, mask]),
                                       label[train_idx], params['batch_size'], device, True)
            val_loader = make_loader(scaler.transform(data[val_idx][:, mask]),
                                     label[val_idx], params['batch_size'], device)
            model = make_model(int(mask.sum()), params, device, seed + fold)
            optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'])
            states.append((model, optimizer, train_loader, val_loader))
        stopper = EarlyStopping(patience=patience)
        candidate_score, candidate_epoch = -float('inf'), 1
        for epoch in range(1, max_epochs + 1):
            scores = []
            for model, optimizer, train_loader, val_loader in states:
                train_epoch(model, train_loader, optimizer, params['lambda_l1'])
                scores.append(evaluate(model, val_loader))
            mean_score = float(np.mean(scores))
            if mean_score > candidate_score:
                candidate_score, candidate_epoch = mean_score, epoch
            stopper(mean_score)
            if stopper.early_stop:
                break
        print(f'Inner CV: PCC={candidate_score:.4f}, epochs={candidate_epoch}, params={params}')
        if best is None or candidate_score > best['inner_PCC']:
            best = dict(params=dict(params), epochs=candidate_epoch, inner_PCC=candidate_score)
        del states
    return best


def refit_model(data, label, selection, device, seed):
    mask, scaler = fit_preprocessing(data)
    params = selection['params']
    loader = make_loader(scaler.transform(data[:, mask]), label,
                         params['batch_size'], device, True)
    model = make_model(int(mask.sum()), params, device, seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'])
    for _ in range(selection['epochs']):
        loss = train_epoch(model, loader, optimizer, params['lambda_l1'])
    return model, mask, scaler, loss


def run_cross_validation(data, label, cv, learning_rate, batch_size, hidden_dim,
                         output_dim, kernel_size, patience, DEVICE,
                         hidden_dropout_prob, gate_dropout_prob, repeat, result_txt,
                         lambda_l1=0.0005, num_channels=8, norm_type='instance',
                         input_size=None, top_k_folds=None, max_epochs=500,
                         param_grid=None):
    """Repeated 5 x 3 nested CV; importances use held-out outer samples only."""
    if output_dim != 1:
        raise ValueError('Nested CV currently supports a single regression target.')
    if repeat < 1 or max_epochs < 1 or patience < 1:
        raise ValueError('repeat, max_epochs and patience must be positive.')
    if cv is not None and cv.get_n_splits() != 5:
        raise ValueError('Outer cross-validation must have exactly five folds.')
    base_params = dict(lr=learning_rate, batch_size=batch_size, hidden_size=hidden_dim,
                       kernel_size=kernel_size, hidden_dropout_prob=hidden_dropout_prob,
                       gate_dropout_prob=gate_dropout_prob, lambda_l1=lambda_l1,
                       num_channels=num_channels, norm_type=norm_type)
    if param_grid is None:
        param_grid = {'lr': [learning_rate / 3, learning_rate, learning_rate * 3]}
    unknown = set(param_grid) - set(base_params)
    if unknown:
        raise ValueError(f'Unknown hyperparameters: {sorted(unknown)}')
    candidates = [dict(base_params, **values) for values in ParameterGrid(param_grid)]
    if len(candidates) < 2:
        raise ValueError('Provide at least two hyperparameter configurations for selection.')
    records, importances = [], []
    for repeat_idx in range(repeat):
        outer_cv = cv if cv is not None and repeat_idx == 0 else KFold(
            n_splits=5, shuffle=True, random_state=42 + repeat_idx)
        for fold, (train_idx, test_idx) in enumerate(outer_cv.split(data)):
            seed = 1000 + repeat_idx * 100 + fold * 10
            selection = select_parameters(data[train_idx], label[train_idx], candidates,
                                          max_epochs, patience, DEVICE, seed)
            model, mask, scaler, _ = refit_model(
                data[train_idx], label[train_idx], selection, DEVICE, seed + 3)
            test_loader = make_loader(scaler.transform(data[test_idx][:, mask]),
                                      label[test_idx], selection['params']['batch_size'], DEVICE)
            # Evaluate once, after refitting on the entire outer training fold.
            score = evaluate(model, test_loader)
            model.eval()
            with torch.no_grad():
                gates = torch.cat([model(x, return_gate_weights=True)[1].cpu()
                                   for x, _ in test_loader])
                effective = gates.mean(dim=0).unsqueeze(1) * model.path_feature.weight.cpu()
                weights = np.zeros(data.shape[1])
                weights[mask] = effective.abs().mean(dim=0).numpy()
            # Filtered-out genes contribute zero; all folds share original gene order.
            importances.append(weights)
            records.append(dict(repeat=repeat_idx + 1, fold=fold + 1, PCC=score,
                                epochs=selection['epochs'], inner_PCC=selection['inner_PCC'],
                                params=json.dumps(selection['params'], sort_keys=True)))
            print(f'Repeat {repeat_idx + 1} Fold {fold + 1}: outer PCC={score:.4f}')
    with open(result_txt, 'w', encoding='utf-8') as handle:
        pd.DataFrame(records).to_csv(handle, sep='\t', index=False)
        scores = np.array([record['PCC'] for record in records])
        handle.write(f'\nmean_PCC\n{scores.mean():.6f}\n')
    if top_k_folds is not None:
        print('top_k_folds is ignored: every outer fold contributes equally to importance; '
              'outer test PCC is never used to select folds.')
    # Save individual scores for auditing; rank only AFTER averaging raw scores.
    fold_scores = pd.DataFrame(np.stack(importances).T,
                              columns=[f"repeat_{r['repeat']}_fold_{r['fold']}" for r in records])
    fold_scores.to_csv(str(Path(result_txt).with_suffix('')) + '_fold_importance_scores.csv',
                       index_label='gene_index')
    return np.mean(importances, axis=0), candidates


def predict(model, data, device):
    model.eval()
    with torch.no_grad():
        output = model(data.to(device))
        return output

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GATE Model for training and prediction.")

    # Model parameters
    parser.add_argument('--hidden_size', type=int, default=64, help='Hidden layer size')
    parser.add_argument('--kernel_size', type=int, default=3, help='Kernel size for CNN')
    parser.add_argument('--hidden_dropout_prob', type=float, default=0.1, help='Dropout probability for hidden layers')
    parser.add_argument('--gate_dropout_prob', type=float, default=0.1, help='Dropout probability for gate mechanism')
    parser.add_argument('--num_channels', type=int, default=8, help='Number of channels in CNN')
    parser.add_argument('--norm_type', type=str, default='instance', choices=['batch', 'group', 'layer', 'instance', 'none'], help='Normalization type')

    # Training parameters
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'predict'], help='Mode of operation: train or predict')
    parser.add_argument('--epochs', type=int, default=500, help='Maximum inner-CV epochs; refit epochs are selected by inner CV')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
    parser.add_argument('--model_path', type=str, default='GATE_model.pth', help='Path to save/load model')
    parser.add_argument('--data_path', type=str, help='Path to input data (for training or prediction)')
    parser.add_argument('--pheno_path', type=str, help='Path to pheno(for training)')
    parser.add_argument('--trait_column', type=str, default='0', help='Column index (0-based) or name of the trait to predict from pheno_path.Default is the first column.')
    parser.add_argument('--lambda_l1', type=float, default=0.0005, help='L1 regularization strength for gate weights')
    parser.add_argument('--repeat', type=int, default=5, help='Number of times to repeat the cross-validation')
    parser.add_argument('--result_txt', type=str, default='results.txt', help='Path to save training results')
    parser.add_argument('--top_k_folds', type=int, default=None, help='Deprecated and ignored; importance averages all outer folds')

    parser.add_argument('--param_grid', type=str, default=None,
                        help='JSON file mapping hyperparameter names to lists; default searches lr/3, lr, lr*3')

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.mode == 'train':
        # Load data
        transcriptome = pd.read_csv(args.data_path, index_col=0)
        pheno = pd.read_csv(args.pheno_path, index_col=0)

        common_index = transcriptome.index.intersection(pheno.index)
        transcriptome = transcriptome.loc[common_index]
        pheno = pheno.loc[common_index]

        # Keep raw columns: each CV training split learns its own feature filter.
        gene_names = transcriptome.columns.tolist()
        data = transcriptome.values
        
        try:
            trait_column = int(args.trait_column)
            label = pheno.iloc[:, trait_column].values.reshape(-1, 1)
        except ValueError:
            if args.trait_column in pheno.columns:
                label = pheno[args.trait_column].values.reshape(-1, 1)
            else:
                print(f"Error: Trait column '{args.trait_column}' not found in labels file.")
                import sys
                sys.exit(1)

        input_size = data.shape[1] 
        cv_splitter = KFold(n_splits=5, shuffle=True, random_state=42)

        param_grid = None
        if args.param_grid:
            with open(args.param_grid, encoding='utf-8') as handle:
                param_grid = json.load(handle)

        feature_importances, candidates = run_cross_validation(
            data=data,
            label=label,
            cv=cv_splitter,
            learning_rate=args.lr,
            batch_size=args.batch_size,
            hidden_dim=args.hidden_size,
            output_dim=1,
            kernel_size=args.kernel_size,
            patience=30,
            DEVICE=device,
            hidden_dropout_prob=args.hidden_dropout_prob,
            gate_dropout_prob=args.gate_dropout_prob,
            repeat=args.repeat,
            result_txt=args.result_txt,
            lambda_l1=args.lambda_l1,
            num_channels=args.num_channels,
            norm_type=args.norm_type,
            input_size=input_size,
            top_k_folds=args.top_k_folds,
            max_epochs=args.epochs,
            param_grid=param_grid
        )

        if feature_importances is not None:
            importance_df = pd.DataFrame({
                'gene': gene_names,
                'importance': feature_importances.flatten()
            })
            importance_df = importance_df.sort_values(by='importance', ascending=False)
            importance_filename = str(Path(args.result_txt).with_suffix('')) + '_gene_importance_scores.csv'
            importance_df.to_csv(importance_filename, index=False, encoding='utf-8')
            print(f"Gene importance scores saved to {importance_filename}")

        print("Training process completed successfully.")

        # Independent inner CV chooses the deployable model's configuration/epochs.
        # This model does not contribute to the CV importance CSV or outer PCCs.
        print("\n==== Selecting and training final model on all data ====")
        final_selection = select_parameters(data, label, candidates, args.epochs, 30,
                                            device, seed=100000)
        final_model, final_mask, scaler_final, final_loss = refit_model(
            data, label, final_selection, device, seed=100003)
        final_params = final_selection['params']
        if args.model_path:
            checkpoint = {
                'model_state_dict': copy_state_dict(final_model),
                'scaler': scaler_final,
                'gene_names': np.asarray(gene_names)[final_mask].tolist(),
                'input_size': int(final_mask.sum()),
                'model_params': {key: final_params[key] for key in (
                    'hidden_size', 'kernel_size', 'hidden_dropout_prob',
                    'gate_dropout_prob', 'num_channels', 'norm_type')},
                'selection': final_selection,
                'training_loss': final_loss,
            }
            torch.save(checkpoint, args.model_path)
            print(f"Final model saved to {args.model_path}; epochs={final_selection['epochs']}")

    elif args.mode == 'predict':
        predict_df = pd.read_csv(args.data_path, index_col=0)
        sample_names = predict_df.index.tolist()

        if not args.model_path:
            print("Error: '--model_path' is required for prediction mode.")
            import sys
            sys.exit(1)

        checkpoint = load_torch_checkpoint(args.model_path, device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            gene_names = checkpoint['gene_names']
            predict_df = prepare_prediction_features(predict_df, gene_names)
            scaler = checkpoint['scaler']
            scaled_data = scaler.transform(predict_df.values)
            input_size = checkpoint.get('input_size', len(gene_names))
            model_params = checkpoint.get('model_params', {})
            state_dict = checkpoint['model_state_dict']
        else:
            predict_df, gene_names = prepare_training_features(predict_df)
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(predict_df.values)
            input_size = predict_df.shape[1]
            model_params = {}
            state_dict = checkpoint

        data = torch.from_numpy(scaled_data).float()
        model = GATE(
            input_size=input_size,
            hidden_size=model_params.get('hidden_size', args.hidden_size),
            output_dim=1,
            kernel_size=model_params.get('kernel_size', args.kernel_size),
            hidden_dropout_prob=model_params.get('hidden_dropout_prob', args.hidden_dropout_prob),
            gate_dropout_prob=model_params.get('gate_dropout_prob', args.gate_dropout_prob),
            num_channels=model_params.get('num_channels', args.num_channels),
            norm_type=model_params.get('norm_type', args.norm_type),
        ).to(device)
        model.load_state_dict(state_dict)
        print(f"Model loaded from {args.model_path}")

        predictions = predict(model, data, device)
        predictions_np = predictions.cpu().numpy().flatten()
        
        # Create results DataFrame
        results_df = pd.DataFrame({
            'Sample': sample_names,
            'Prediction': predictions_np
        })
        
        # Save predictions to CSV
        output_file = args.data_path.replace('.csv', '_predictions.csv')
        results_df.to_csv(output_file, index=False, encoding='utf-8')
        print(f"\nPredictions saved to {output_file}")
        print(f"\nFirst 10 predictions:")
        print(results_df.head(10).to_string(index=False)) 
