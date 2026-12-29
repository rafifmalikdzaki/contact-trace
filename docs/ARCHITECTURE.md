# Mathematical & System Architecture

## 1. Ground-Plane Homography (8-DOF DLT)

Pedestrians detected as bounding boxes $(x_1, y_1, x_2, y_2)$ in normalized image coordinates $[0,1]^2$ are anchored at their **ground-contact foot-point**:

$$p_{\text{img}} = \left(\frac{x_1 + x_2}{2},\; y_2\right)$$

Using 4 user-calibrated ground-plane corners $\{(u_k, v_k)\}_{k=1}^4$ mapped to metric coordinates $\{(X_k, Y_k)\}_{k=1}^4$ over a $W \times H$ meter rectangle, we solve the $8 \times 8$ Direct Linear Transform (DLT) system ($h_{33} = 1$) via Gaussian elimination with partial pivoting to obtain $H \in \mathbb{R}^{3\times 3}$ and its inverse $H^{-1}$.

Forward projection (image $\to$ meters):

$$p_{\text{world}} = \frac{1}{h_{31} u + h_{32} v + 1} \begin{bmatrix} h_{11} u + h_{12} v + h_{13} \\ h_{21} u + h_{22} v + h_{23} \end{bmatrix}$$

## 2. Radius-Clipped Metric Voronoi Tessellation

Given $N$ tracked pedestrians $\{p_i\}_{i=1}^N \subset \mathbb{R}^2$ in meters:

1. Compute the Delaunay triangulation and dual Voronoi diagram in metric coordinates (`d3-delaunay` in TypeScript, `scipy.spatial.Voronoi` in Python).
2. Clip each unbounded/outer Voronoi cell $V_i$ using the **Sutherland-Hodgman convex polygon clipping algorithm** against:
   - A 24-vertex regular polygon approximating the circle $B(p_i, R_{\max})$ with default $R_{\max} = 3.6\text{m}$ (Hall's Public Space boundary), and
   - The calibrated metric ROI $[0, W] \times [0, H]$.
3. Compute exact personal-space area via the **Shoelace formula**:

$$A_i = \frac{1}{2} \left| \sum_{k=0}^{m-1} (x_k y_{k+1} - x_{k+1} y_k) \right|, \qquad R_i = \sqrt{\frac{A_i}{\pi}}$$

4. Project the clipped polygon vertices back to image space through $H^{-1}$ for perspective-correct rendering.

## 3. Hall's Proxemics Classification

Using the Delaunay nearest-neighbor metric distance $d_{\min}(i) = \min_{j \neq i} \|p_i - p_j\|_2$:

| Zone | Metric Distance $d_{\min}$ | Interpretation |
| :--- | :--- | :--- |
| `INTIMATE` | $< 0.45\text{m}$ | Direct physical / high-risk droplet proximity |
| `PERSONAL` | $[0.45\text{m},\; 1.20\text{m})$ | Close conversational / elevated aerosol exposure |
| `SOCIAL` | $[1.20\text{m},\; 3.60\text{m})$ | Standard social interaction boundary |
| `PUBLIC` | $\ge 3.60\text{m}$ | Open public separation |

## 4. Spatio-Temporal Contact Tracing & Exposure Integral

For every tracked pair $(i, j)$ with $i < j$:

- **Close-contact episode**: Activated when $d_{ij}(t) \le D_{\text{thresh}}$ (default $2.0\text{m}$) and held open through brief detector occlusions via a hysteresis grace window ($\Delta t_{\text{grace}} = 1.5\text{s}$).
- **Exponential-decay exposure score**:

$$E_{ij} = \sum_{t:\; d_{ij}(t) \le D_{\text{thresh}}} \exp\left(-\frac{d_{ij}(t)}{d_0}\right)\,\Delta t, \qquad d_0 = \max(0.5,\; 0.5\,D_{\text{thresh}})$$

- **Index-Case Chain Tracing**: Selecting any pedestrian $s$ triggers a 2-hop breadth-first traversal over active/confirmed edges to surface **1st-degree (direct)** and **2nd-degree (secondary)** exposure chains.
