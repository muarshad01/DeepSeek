#### $\text{Attention}(Q,K,V)$ 
$$
\begin{align}
   S &= \text{casual mask}\bigg(\frac{Q \times K^T}{\sqrt{d_{keys}}}\bigg)\\
   A &= \text{softmax}\bigg(\text{casual mask}\bigg(\frac{Q \times K^T}{\sqrt{d_{keys}}}\bigg)\bigg)\\
   O &= A \times V\\
\end{align}
$$

***

## softmax
1. Normal softmax
2. Safe softmx

#### Example: Normal Softmax
$$
\begin{align}
      \\{q_1k_1^T, q_1k_2^T, q_1k_3^T, q_1k_4^T, q_1k_5^T,q_1k_6^T\\} &= \\{s_1, s_2, s_3, s_4, s_5, s_6\\} \\
      &= \bigg\\{\frac{e^{s_1}}{\text{sum}},\frac{e^{s_2}}{\text{sum}},\frac{e^{s_3}}{\text{sum}},\frac{e^{s_4}}{\text{sum}},\frac{e^{s_5}}{\text{sum}},\frac{e^{s_6}}{\text{sum}},\bigg\\} \\ 
   \text{sum} =  \sum_{i} e^{s_i} &= e^{s_1} + e^{s_2} + e^{s_3} + e^{s_4} + e^{s_5} + e^{s_6} \\
\end{align}
$$


#### Example: Safe Softmax
$$
\begin{align}
 \\{q_1k_1^T, q_1k_2^T, q_1k_3^T, q_1k_4^T, q_1k_5^T,q_1k_6^T\\} &= \\{s_1, s_2, s_3, s_4, s_5, s_6\\} \\
  &= \bigg\\{\frac{e^{s_1-\text{m}}}{\text{sum}},\frac{e^{s_2-\text{m}}}{\text{sum}},\frac{e^{s_3-\text{m}}}{\text{sum}},\frac{e^{s_4-\text{m}}}{\text{sum}},\frac{e^{s_5-\text{m}}}{\text{sum}},\frac{e^{s_6-\text{m}}}{\text{sum}},\bigg\\} \\
m  = \sum_{i}^{n}s_i &= \max\\{s_1, s_2, s_3, s_4, s_5, s_6\\} \\
 \text{sum} &= e^{s_1-\text{m}} + e^{s_2-\text{m}} + e^{s_3-\text{m}} + e^{s_4-\text{m}} + e^{s_5-\text{m}} + e^{s_6-\text{m}} \\
\end{align}
$$

* For numerical stability we subtract $m$, it confines the exp values in the range of -inf to 0.

* __Peaky Output__:
   * Softmax gives more attention to higher values and less attention to lower values.
   * Probabilities of a row b/w 0-1
   * Sum of row values sum = 1

***

#### Why divide by $\sqrt{d_{keys}}$ ?
* With increasing dimension the variance of $Q \times K^T$ can become vary large. This is not good when we compute gradients ($\frac{\partial L}{\partial W}$) during back-propogation as we want variance to be consistent.
* Variance scales as $\sqrt{d_{keys}}$
* We want variance to stay as close to one, which ensures back-propogation will happen in a seamless manner.

***

#### Why we need LN?
  * LN solves the __problem of internal co-variate shift.__
  * Everytime a new input sample comes into a NN, if the distribution of those input samples is different then the training becomes very hard.
  * We want the mean ($$\mu=0$$) and standard-deviation ($$\sigma=1$$) to be same.

***
