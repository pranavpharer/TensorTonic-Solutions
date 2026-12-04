import numpy as np
import math
def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    
    # Write code here
    # pe = [[0.0] * d_model for _ in range (seq_len)]
    # for pos in range(seq_len):
    #     for i in range (0,d_model,2):
    #         div = base**(i/d_model)    
    #         pe[pos][i]=math.sin(pos/div)
    #         if i+1 < d_model:
    #             pe[pos][i+1]=math.cos(pos/div)
    # return np.asarray(pe)            
    # pass
    T, d = int(seq_len), int(d_model)
    pos = np.arange(T, dtype=float)[:, None]
    i = np.arange((d + 1) // 2, dtype=float)[None, :]
    div = np.power(base, (2 * i) / d)
    angles = pos / div
    pe = np.zeros((T, d), dtype=float)
    pe[:, 0::2] = np.sin(angles[:, :(d + 1) // 2])[:, :len(pe[0, 0::2])]
    pe[:, 1::2] = np.cos(angles[:, :d // 2])[:, :len(pe[0, 1::2])]
    return pe