#%%
"""
Channel Sequence Forecasting Model
====================================
Treats marketing channel sequences like an LLM treats text tokens.
Uses LSTM to learn channel transition patterns and predict conversion likelihood.

Approach:
- Channels become "tokens" in our vocabulary
- Paths become "sentences" 
- Model learns: P(next_channel | previous_channels) and P(conversion | full_path)
- Attribution derived from: how much each channel contributes to conversion probability
"""

import pandas as pd
import numpy as np
import random
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# STEP 1: Generate Synthetic Data (Converting + Non-Converting Paths)
# ============================================================================

channels = pd.Series([
    'Display',
    'Paid Social', 
    'Paid Search',
    'Organic Search',
    'CRM',
    'Affiliate',
    'OTT'
])

# Create channel to ID mapping (like tokenizer vocab)
channel_to_id = {ch: i+1 for i, ch in enumerate(channels)}  # 0 reserved for padding
channel_to_id['<START>'] = len(channels) + 1
channel_to_id['<END>'] = len(channels) + 2

id_to_channel = {v: k for k, v in channel_to_id.items()}
VOCAB_SIZE = len(channel_to_id)

print("Channel Vocabulary:")
for ch, idx in channel_to_id.items():
    print(f"  {idx:2d}: {ch}")

# Generate converting paths (lead to conversion)
convCount = 500  # More data for better model
convIDs = [f"conv_{i}" for i in range(convCount)]

# Generate non-converting paths (no conversion)
nonConvCount = 1500  # More non-converting to make it realistic
nonConvIDs = [f"nonconv_{i}" for i in range(nonConvCount)]

pathDF = pd.DataFrame()

# Converting paths - tend to have more touchpoints and certain patterns
for i in convIDs:
    # Converting paths tend to be shorter and include high-intent channels
    k = random.randint(2, 12)
    # Weight towards Paid Search, Organic, CRM for conversions
    weights = [0.08, 0.15, 0.25, 0.20, 0.12, 0.10, 0.10]
    pathSet = random.choices(channels, weights=weights, k=k)
    convPath = pd.merge(
        pd.Series(i, name='path_id'), 
        pd.Series(pathSet, name='channel'), 
        how='cross'
    )
    convPath['converted'] = 1
    pathDF = pd.concat([pathDF, convPath])

# Non-converting paths - tend to be longer, more display/OTT heavy
for i in nonConvIDs:
    k = random.randint(1, 20)
    # Weight towards Display, OTT for non-conversions
    weights = [0.25, 0.15, 0.12, 0.15, 0.08, 0.15, 0.10]
    pathSet = random.choices(channels, weights=weights, k=k)
    nonConvPath = pd.merge(
        pd.Series(i, name='path_id'), 
        pd.Series(pathSet, name='channel'), 
        how='cross'
    )
    nonConvPath['converted'] = 0
    pathDF = pd.concat([pathDF, nonConvPath])

pathDF = pathDF.reset_index(drop=True)
pathDF['tp_order'] = pathDF.groupby('path_id').cumcount()
pathDF['channelID'] = pathDF['channel'].map(channel_to_id)

print(f"\nGenerated {len(pathDF)} touchpoints across {len(pathDF['path_id'].unique())} paths")
print(f"  - Converting: {pathDF[pathDF['converted']==1]['path_id'].nunique()} paths")
print(f"  - Non-converting: {pathDF[pathDF['converted']==0]['path_id'].nunique()} paths")

# %%
# ============================================================================
# STEP 2: Prepare Sequences for LSTM Training
# ============================================================================

def create_sequences(df, max_len=20):
    """Create padded sequences for training"""
    sequences = []
    labels_next = []
    labels_conv = []
    
    for path_id, group in df.groupby('path_id'):
        channels_seq = group['channelID'].tolist()
        converted = group['converted'].iloc[0]
        
        # Create sequences of varying lengths for next-token prediction
        for seq_len in range(1, min(len(channels_seq), max_len)):
            seq = channels_seq[:seq_len]
            next_token = channels_seq[seq_len] if seq_len < len(channels_seq) else channel_to_id['<END>']
            
            # Pad to max_len
            padded_seq = seq + [0] * (max_len - len(seq))
            
            sequences.append(padded_seq)
            labels_next.append(next_token)
            labels_conv.append(converted)
    
    return np.array(sequences), np.array(labels_next), np.array(labels_conv)

MAX_LEN = 30
X, y_next, y_conv = create_sequences(pathDF, MAX_LEN)

print(f"\nTraining data shape: {X.shape}")
print(f"  - Sequences: {X.shape[0]}")
print(f"  - Sequence length: {X.shape[1]}")
print(f"  - Conversion rate: {y_conv.mean():.2%}")

# %%
# ============================================================================
# STEP 3: Build LSTM Model (LLM-style)
# ============================================================================

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Check for MPS (Apple Silicon) or CUDA
device = torch.device('mps' if torch.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nUsing device: {device}")

class ChannelLSTM(nn.Module):
    """
    LSTM-based sequence model treating channels like tokens in an LLM.
    
    Two heads:
    1. Next channel prediction (language modeling head)
    2. Conversion prediction (classification head)
    """
    
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128, num_layers=2, dropout=0.3):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, 
                           batch_first=True, dropout=dropout if num_layers > 1 else 0,
                           bidirectional=True)
        
        # Language model head (predict next channel)
        self.lm_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, vocab_size)
        )
        
        # Conversion head (predict conversion probability)
        self.conv_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # x: (batch, seq_len)
        embedded = self.embedding(x)  # (batch, seq_len, embed_dim)
        
        lstm_out, _ = self.lstm(embedded)  # (batch, seq_len, hidden_dim*2)
        
        # Use last timestep for predictions
        last_out = lstm_out[:, -1, :]  # (batch, hidden_dim*2)
        
        # Next token logits
        next_token_logits = self.lm_head(last_out)  # (batch, vocab_size)
        
        # Conversion probability
        conv_prob = self.conv_head(last_out)  # (batch, 1)
        
        return next_token_logits, conv_prob.squeeze()

# Initialize model
model = ChannelLSTM(
    vocab_size=VOCAB_SIZE,
    embed_dim=64,
    hidden_dim=128,
    num_layers=2,
    dropout=0.3
).to(device)

print(f"\nModel architecture:")
print(model)

# %%
# ============================================================================
# STEP 4: Train the Model
# ============================================================================

# Prepare DataLoaders
train_dataset = TensorDataset(
    torch.LongTensor(X),
    torch.LongTensor(y_next),
    torch.FloatTensor(y_conv)
)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

# Training setup
lm_criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding
conv_criterion = nn.BCELoss()

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

# Training loop
EPOCHS = 30
print(f"\nTraining for {EPOCHS} epochs...")

model.train()
for epoch in range(EPOCHS):
    total_lm_loss = 0
    total_conv_loss = 0
    total_conv_correct = 0
    total_samples = 0
    
    for batch_x, batch_y_next, batch_y_conv in train_loader:
        batch_x = batch_x.to(device)
        batch_y_next = batch_y_next.to(device)
        batch_y_conv = batch_y_conv.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        next_token_logits, conv_prob = model(batch_x)
        
        # Loss calculations
        lm_loss = lm_criterion(next_token_logits, batch_y_next)
        conv_loss = conv_criterion(conv_prob, batch_y_conv)
        
        # Combined loss (weight conversion more)
        loss = lm_loss + 0.5 * conv_loss
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_lm_loss += lm_loss.item()
        total_conv_loss += conv_loss.item()
        total_conv_correct += ((conv_prob > 0.5) == batch_y_conv.bool()).sum().item()
        total_samples += len(batch_x)
    
    avg_lm_loss = total_lm_loss / len(train_loader)
    avg_conv_loss = total_conv_loss / len(train_loader)
    conv_acc = total_conv_correct / total_samples
    
    scheduler.step(avg_conv_loss)
    
    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch+1:2d}/{EPOCHS} | LM Loss: {avg_lm_loss:.4f} | Conv Loss: {avg_conv_loss:.4f} | Conv Acc: {conv_acc:.2%}")

print("Training complete!")

# %%
# ============================================================================
# STEP 5: Forecast Conversion Probability for Paths
# ============================================================================

model.eval()

def forecast_conversion(channel_path, model, device):
    """
    Forecast conversion probability for a given channel sequence.
    Like an LLM generating probability for next token.
    """
    # Convert to IDs
    seq = [channel_to_id.get(ch, 0) for ch in channel_path]
    
    # Pad
    padded = seq + [0] * (MAX_LEN - len(seq))
    x = torch.LongTensor([padded]).to(device)
    
    with torch.no_grad():
        _, conv_prob = model(x)
    
    return conv_prob.item()

def predict_next_channels(channel_path, top_k=3):
    """Predict most likely next channels (like LLM top-k sampling)"""
    seq = [channel_to_id.get(ch, 0) for ch in channel_path]
    padded = seq + [0] * (MAX_LEN - len(seq))
    x = torch.LongTensor([padded]).to(device)
    
    with torch.no_grad():
        logits, _ = model(x)
    
    probs = torch.softmax(logits, dim=-1)
    top_k_probs, top_k_ids = probs[0].topk(top_k)
    
    results = []
    for prob, idx in zip(top_k_probs, top_k_ids):
        results.append((id_to_channel[idx.item()], prob.item()))
    
    return results

# Test forecasting
test_paths = [
    ['Paid Search'],
    ['Paid Search', 'Organic Search'],
    ['Paid Search', 'Organic Search', 'CRM'],
    ['Display', 'Display', 'Display'],
    ['Display', 'Paid Social', 'Paid Search', 'CRM'],
]

print("\n" + "="*70)
print("CONVERSION FORECASTING - Like an LLM predicting next token")
print("="*70)

for path in test_paths:
    prob = forecast_conversion(path, model, device)
    next_chs = predict_next_channels(path)
    
    print(f"\nPath: {' → '.join(path)}")
    print(f"  Conversion probability: {prob:.2%}")
    print(f"  Top next channels: {', '.join([f'{ch}({p:.1%})' for ch, p in next_chs])}")

# %%
# ============================================================================
# STEP 6: Channel Attribution Using Model Insights
# ============================================================================

print("\n" + "="*70)
print("CHANNEL ATTRIBUTION ANALYSIS")
print("="*70)

def calculate_attribution(model, channel, baseline_path=None):
    """
    Calculate how much a channel contributes to conversion.
    Uses the model to measure the marginal effect of adding a channel.
    """
    # Conversion probability without the channel
    base_prob = forecast_conversion(baseline_path if baseline_path else [], model, device)
    
    # Conversion probability with the channel added
    if baseline_path:
        new_path = baseline_path + [channel]
    else:
        new_path = [channel]
    
    new_prob = forecast_conversion(new_path, model, device)
    
    # Marginal contribution
    marginal = new_prob - base_prob
    
    return {
        'channel': channel,
        'base_prob': base_prob,
        'new_prob': new_prob,
        'marginal_contribution': marginal
    }

# Calculate attribution for each channel (starting from empty path)
print("\nMarginal Contribution of Each Channel (from empty path):")
print("-" * 60)

attributions = []
for ch in channels:
    attr = calculate_attribution(model, ch, [])
    attributions.append(attr)
    print(f"{ch:15s}: Base={attr['base_prob']:.2%} → With={attr['new_prob']:.2%} | Δ={attr['marginal_contribution']:+.2%}")

# Sort by attribution
attributions_sorted = sorted(attributions, key=lambda x: x['marginal_contribution'], reverse=True)

print("\n" + "="*60)
print("CHANNEL RANKING BY ATTRIBUTION")
print("="*60)
for i, attr in enumerate(attributions_sorted, 1):
    print(f"  {i}. {attr['channel']:15s}: {attr['marginal_contribution']:+.2%}")

# %%
# ============================================================================
# STEP 7: Analyze Channel Combinations (Synergy Analysis)
# ============================================================================

print("\n" + "="*70)
print("CHANNEL SYNERGY ANALYSIS - How Channels Work Together")
print("="*70)

# Test key channel combinations
combos = [
    (['Paid Search'], ['Organic Search']),
    (['Paid Search', 'Organic Search'], ['CRM']),
    (['Display'], ['Paid Search']),
    (['Paid Social'], ['Paid Search']),
    (['Paid Search', 'Paid Social'], ['CRM']),
    (['Display', 'OTT'], ['Paid Search']),
]

print("\nSynergy: Effect of adding second channel after first:")
print("-" * 60)

for first, second in combos:
    base_prob = forecast_conversion(first, model, device)
    combined_prob = forecast_conversion(first + second, model, device)
    
    synergy = combined_prob - base_prob
    
    # Individual effects
    first_only = forecast_conversion(first, model, device)
    second_only = forecast_conversion(second, model, device)
    expected_if_independent = first_only + second_only
    
    print(f"{' → '.join(first)} + {' + '.join(second)}:")
    print(f"  Individual: {first_only:.2%} + {second_only:.2%} = {expected_if_independent:.2%}")
    print(f"  Combined:   {combined_prob:.2%}")
    print(f"  Synergy:    {synergy:+.2%} {'(superadditive)' if synergy > 0.01 else '(subadditive)'}")
    print()

# %%
# ============================================================================
# STEP 8: Full Attribution with All Channels Considered
# ============================================================================

# Calculate removal effect: how much does removing each channel hurt conversion?
print("\n" + "="*70)
print("REMOVAL EFFECT ATTRIBUTION")
print("="*70)

# Use a typical high-converting path
typical_path = ['Paid Search', 'Organic Search', 'CRM']
base_prob = forecast_conversion(typical_path, model, device)

print(f"\nBase path: {' → '.join(typical_path)} → {base_prob:.2%}")
print("\nRemoval effect (what happens if we remove each channel):")
print("-" * 60)

removal_effects = []
for i, ch in enumerate(typical_path):
    test_path = typical_path[:i] + typical_path[i+1:]
    new_prob = forecast_conversion(test_path, model, device)
    effect = base_prob - new_prob
    removal_effects.append((ch, effect))
    print(f"  Remove {ch:15s}: {base_prob:.2%} → {new_prob:.2%} (loss: {effect:+.2%})")

# %%
# ============================================================================
# STEP 9: Visualization
# ============================================================================

import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Channel Attribution
ax1 = axes[0, 0]
ch_names = [a['channel'] for a in attributions_sorted]
ch_values = [a['marginal_contribution'] * 100 for a in attributions_sorted]
colors = ['green' if v > 0 else 'red' for v in ch_values]
ax1.barh(ch_names, ch_values, color=colors, alpha=0.7)
ax1.set_xlabel('Marginal Contribution to Conversion (%)')
ax1.set_title('Channel Attribution\n(Marginal Effect on Conversion)')
ax1.axvline(x=0, color='black', linewidth=0.5)

# Plot 2: Conversion by Path Length
ax2 = axes[0, 1]
path_lengths = range(1, 15)
avg_probs = []
for length in path_lengths:
    test_paths = [[ch] * length for ch in channels]
    probs = [forecast_conversion(p, model, device) for p in test_paths]
    avg_probs.append(np.mean(probs))

ax2.plot(path_lengths, avg_probs, 'b-o', linewidth=2, markersize=6)
ax2.set_xlabel('Path Length (# touchpoints)')
ax2.set_ylabel('Avg Conversion Probability')
ax2.set_title('Conversion Probability by Path Length')
ax2.grid(True, alpha=0.3)

# Plot 3: Channel Transition Heatmap
ax3 = axes[1, 0]
transition_matrix = np.zeros((len(channels), len(channels)))

for ch in channels:
    next_preds = predict_next_channels([ch], top_k=len(channels))
    for next_ch, prob in next_preds:
        if next_ch in channel_to_id:
            j = channels.tolist().index(next_ch)
            i = channels.tolist().index(ch)
            transition_matrix[i, j] = prob

im = ax3.imshow(transition_matrix, cmap='YlOrRd', aspect='auto')
ax3.set_xticks(range(len(channels)))
ax3.set_yticks(range(len(channels)))
ax3.set_xticklabels(channels, rotation=45, ha='right')
ax3.set_yticklabels(channels)
ax3.set_xlabel('Next Channel')
ax3.set_ylabel('Current Channel')
ax3.set_title('Channel Transition Probabilities\n(Learned by LSTM)')
plt.colorbar(im, ax=ax3, label='Probability')

# Plot 4: Synergy Heatmap
ax4 = axes[1, 1]
synergy_matrix = np.zeros((len(channels), len(channels)))

for i, ch1 in enumerate(channels):
    for j, ch2 in enumerate(channels):
        if i != j:
            base = forecast_conversion([ch1], model, device)
            combined = forecast_conversion([ch1, ch2], model, device)
            synergy_matrix[i, j] = (combined - base) * 100

im2 = ax4.imshow(synergy_matrix, cmap='RdYlGn', aspect='auto', vmin=-20, vmax=20)
ax4.set_xticks(range(len(channels)))
ax4.set_yticks(range(len(channels)))
ax4.set_xticklabels(channels, rotation=45, ha='right')
ax4.set_yticklabels(channels)
ax4.set_xlabel('Added Channel')
ax4.set_ylabel('Base Channel')
ax4.set_title('Channel Synergy (% conversion change)\nwhen adding channel')
plt.colorbar(im2, ax=ax4, label='Synergy (%)')

plt.tight_layout()
plt.savefig('channel_attribution_analysis.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nVisualization saved to: channel_attribution_analysis.png")

# %%
# ============================================================================
# STEP 10: Summary Statistics
# ============================================================================

print("\n" + "="*70)
print("METHOD 2: FULL PATH ANALYSIS - Generate Attribution for All Paths")
print("="*70)

def generate_full_attribution_report(path_df, model, device):
    """
    Generate complete attribution report for all paths.
    Returns DataFrame with path details and channel credits.
    """
    results = []
    
    # Get unique paths
    for path_id in path_df['path_id'].unique():
        path_data = path_df[path_df['path_id'] == path_id]
        channels_seq = path_data['channel'].tolist()
        converted = path_data['converted'].iloc[0]
        
        # Get predicted conversion probability
        conv_prob = forecast_conversion(channels_seq, model, device)
        
        # Calculate credits using removal effect (Shapley-style)
        base_prob = forecast_conversion([], model, device)
        credits = {}
        
        for i, channel in enumerate(channels_seq):
            # Path without this channel
            path_without = channels_seq[:i] + channels_seq[i+1:]
            prob_without = forecast_conversion(path_without, model, device)
            
            # Credit = what we lose if we remove this channel
            # Using current path probability
            credits[channel] = (conv_prob - prob_without) * 100
        
        results.append({
            'path_id': path_id,
            'path': ' → '.join(channels_seq),
            'num_touches': len(channels_seq),
            'actual_converted': bool(converted),
            'predicted_conversion_prob': conv_prob,
            'credits': credits
        })
    
    return pd.DataFrame(results)

# Generate full attribution report
print("\nGenerating attribution report for all paths...")
attribution_report = generate_full_attribution_report(pathDF, model, device)

print(f"\nAttribution Report Generated: {len(attribution_report)} paths")
print("\nSample Paths with Attribution:")
print("-" * 80)

for idx, row in attribution_report.head(5).iterrows():
    print(f"\nPath: {row['path']}")
    print(f"  Actual: {'CONVERTED' if row['actual_converted'] else 'NOT CONVERTED'}")
    print(f"  Predicted: {row['predicted_conversion_prob']:.1%}")
    print(f"  Credits: {row['credits']}")

# %%
# ============================================================================
# AGGREGATE CHANNEL PERFORMANCE
# ============================================================================

def aggregate_channel_credits(attribution_report):
    """
    Sum up all credit across paths for each channel.
    """
    from collections import defaultdict
    
    channel_totals = defaultdict(lambda: {'positive': 0, 'negative': 0, 'paths': 0})
    
    for _, row in attribution_report.iterrows():
        for ch, credit in row['credits'].items():
            if credit > 0:
                channel_totals[ch]['positive'] += credit
            else:
                channel_totals[ch]['negative'] += abs(credit)
            channel_totals[ch]['paths'] += 1
    
    # Calculate net and average
    summary = []
    for ch, data in channel_totals.items():
        net = data['positive'] - data['negative']
        avg = net / data['paths'] if data['paths'] > 0 else 0
        summary.append({
            'channel': ch,
            'total_positive_credit': round(data['positive'], 2),
            'total_negative_credit': round(data['negative'], 2),
            'net_credit': round(net, 2),
            'avg_credit_per_path': round(avg, 4),
            'appearances': data['paths']
        })
    
    return pd.DataFrame(summary).sort_values('net_credit', ascending=False)

# Generate aggregate report
print("\n" + "="*70)
print("AGGREGATE CHANNEL ATTRIBUTION - Total Credit by Channel")
print("="*70)

channel_summary = aggregate_channel_credits(attribution_report)

print("\n{:<15} {:>12} {:>12} {:>12} {:>12} {:>10}".format(
    'Channel', 'Positive', 'Negative', 'Net Credit', 'Avg/Path', 'Paths'))
print("-" * 80)

for _, row in channel_summary.iterrows():
    print("{:<15} {:>+12.2f} {:>+12.2f} {:>+12.2f} {:>+12.4f} {:>10}".format(
        row['channel'],
        row['total_positive_credit'],
        row['total_negative_credit'],
        row['net_credit'],
        row['avg_credit_per_path'],
        row['appearances']
    ))

# Save reports to CSV
attribution_report.to_csv('path_attribution_report.csv', index=False)
channel_summary.to_csv('channel_attribution_summary.csv', index=False)
print("\n✅ Reports saved:")
print("   - path_attribution_report.csv (detailed path-level)")
print("   - channel_attribution_summary.csv (aggregate by channel)")

# %%
# ============================================================================
# MODEL VALIDATION METRICS
# ============================================================================

print("\n" + "="*70)
print("MODEL VALIDATION - How Do We Know This Works?")
print("="*70)

# Calculate actual vs predicted
attribution_report['predicted_converted'] = attribution_report['predicted_conversion_prob'] > 0.5
attribution_report['correct'] = attribution_report['actual_converted'] == attribution_report['predicted_converted']

accuracy = attribution_report['correct'].mean()
print(f"\nOverall Accuracy: {accuracy:.1%}")

# Precision/Recall for conversion prediction
tp = ((attribution_report['actual_converted']) & (attribution_report['predicted_converted'])).sum()
fp = ((~attribution_report['actual_converted']) & (attribution_report['predicted_converted'])).sum()
fn = ((attribution_report['actual_converted']) & (~attribution_report['predicted_converted'])).sum()

precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0

print(f"Conversion Detection:")
print(f"  - Precision: {precision:.1%}")
print(f"  - Recall: {recall:.1%}")

# Compare to baseline (random attribution)
print(f"\nComparison to Simple Baselines:")
random_baseline = pathDF['converted'].mean()
print(f"  - Random baseline accuracy: {random_baseline:.1%}")
print(f"  - Our model accuracy: {accuracy:.1%}")
print(f"  - Improvement: {(accuracy - random_baseline)*100:+.1f} percentage points")

# %%
# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "="*70)
print("SUMMARY: KEY INSIGHTS FROM NEURAL SEQUENCE MODEL")
print("="*70)

print("\n📊 TOP ATTRIBUTING CHANNELS (highest marginal contribution):")
for i, attr in enumerate(attributions_sorted[:3], 1):
    print(f"   {i}. {attr['channel']}: +{attr['marginal_contribution']:.1%}")

print("\n🔄 STRONGEST TRANSITIONS (most likely channel sequences):")
# Find top transitions
transitions = []
for ch in channels:
    next_preds = predict_next_channels([ch], top_k=3)
    for next_ch, prob in next_preds:
        transitions.append((ch, next_ch, prob))

transitions_sorted = sorted(transitions, key=lambda x: x[2], reverse=True)[:5]
for ch1, ch2, prob in transitions_sorted:
    print(f"   {ch1} → {ch2}: {prob:.1%}")

print("\n🤝 BEST CHANNEL COMBINATIONS (synergy for conversion):")
best_synergies = []
for i, ch1 in enumerate(channels):
    for j, ch2 in enumerate(channels):
        if i != j:
            base = forecast_conversion([ch1], model, device)
            combined = forecast_conversion([ch1, ch2], model, device)
            synergy = combined - base
            if synergy > 0.05:  # Only show positive synergies
                best_synergies.append((ch1, ch2, synergy))

best_synergies_sorted = sorted(best_synergies, key=lambda x: x[2], reverse=True)[:5]
for ch1, ch2, syn in best_synergies_sorted:
    print(f"   {ch1} + {ch2}: +{syn:.1%} conversion lift")

print("\n" + "="*70)
print("MODEL READY FOR DEPLOYMENT!")
print("="*70)
print(f"\nYou can now use this model to:")
print("  • Forecast conversion probability for any channel path")
print("  • Attribute conversion credit to channels")
print("  • Identify optimal channel sequences")
print("  • Discover channel synergies")
print("\n📁 Output Files:")
print("  • path_attribution_report.csv - Detailed path-level analysis")
print("  • channel_attribution_summary.csv - Aggregate by channel")
print("  • channel_attribution_analysis.png - Visualization")
