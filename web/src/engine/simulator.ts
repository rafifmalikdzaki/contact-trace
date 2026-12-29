import { worldToImage } from './homography';
import { SpatialHashGrid } from './spatialGrid';
import { formatTrackTag } from './tracker';
import type { HomographyMatrix, Point2D, TrackedPerson } from './types';

interface SimAgent {
  id: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
  goalX: number;
  goalY: number;
  desiredSpeed: number;
  coatColor: string;
  heightM: number;
  stridePhase: number;
}

const COAT_PALETTE = [
  '#14171d',
  '#1c2029',
  '#232730',
  '#181c24',
  '#2b2f3a',
  '#161920',
  '#323642',
  '#1f242e',
];

/**
 * Deterministic PRNG (Mulberry32) so the default crossing demo starts
 * with a well-composed Shibuya-style pedestrian distribution.
 */
function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Realistic overhead urban crosswalk pedestrian simulator using a lightweight
 * Helbing social-force model (goal attraction + personal-space repulsion).
 */
export class CrossingSimulator {
  private agents: SimAgent[] = [];
  private grid = new SpatialHashGrid<SimAgent>(1.6);
  private widthM: number;
  private heightM: number;
  private rng: () => number;
  private nextId = 101;
  private targetCount: number;

  constructor(widthM = 18, heightM = 14, targetCount = 48, seed = 2027) {
    this.widthM = widthM;
    this.heightM = heightM;
    this.targetCount = targetCount;
    this.rng = createRng(seed);
    this.populateInitial();
  }

  public setTargetCount(count: number): void {
    this.targetCount = Math.max(8, Math.min(500, count));
    while (this.agents.length < this.targetCount) {
      this.agents.push(this.spawnAgent(false));
    }
    if (this.agents.length > this.targetCount) {
      this.agents.length = this.targetCount;
    }
  }

  public getTargetCount(): number {
    return this.targetCount;
  }

  public getAgents(): ReadonlyArray<SimAgent> {
    return this.agents;
  }

  public reset(seed = 2027): void {
    this.rng = createRng(seed);
    this.nextId = 101;
    this.agents = [];
    this.populateInitial();
  }

  private populateInitial(): void {
    for (let i = 0; i < this.targetCount; i++) {
      this.agents.push(this.spawnAgent(true));
    }
    // Place #0143 (or central subject) near the center of the crossing for instant visual focus
    if (this.agents.length >= 10) {
      const hero = this.agents[Math.min(42, this.agents.length - 1)];
      hero.id = 143;
      hero.x = this.widthM * 0.48;
      hero.y = this.heightM * 0.47;
      hero.goalX = this.widthM * 0.85;
      hero.goalY = this.heightM * 0.62;
    }
  }

  private spawnAgent(anywhere: boolean): SimAgent {
    const r = this.rng;
    const lane = Math.floor(r() * 4);
    let x: number;
    let y: number;
    let goalX: number;
    let goalY: number;

    if (anywhere) {
      x = 0.8 + r() * (this.widthM - 1.6);
      y = 0.8 + r() * (this.heightM - 1.6);
      const angle = r() * Math.PI * 2;
      goalX = x + Math.cos(angle) * 20;
      goalY = y + Math.sin(angle) * 20;
    } else if (lane === 0) {
      // West -> East crosswalk
      x = 0.3;
      y = 1.0 + r() * (this.heightM - 2.0);
      goalX = this.widthM + 2;
      goalY = Math.max(1, Math.min(this.heightM - 1, y + (r() - 0.5) * 4));
    } else if (lane === 1) {
      // East -> West crosswalk
      x = this.widthM - 0.3;
      y = 1.0 + r() * (this.heightM - 2.0);
      goalX = -2;
      goalY = Math.max(1, Math.min(this.heightM - 1, y + (r() - 0.5) * 4));
    } else if (lane === 2) {
      // North -> South diagonal stream
      x = 1.5 + r() * (this.widthM - 3.0);
      y = 0.3;
      goalX = Math.max(1, Math.min(this.widthM - 1, x + (r() - 0.5) * 6));
      goalY = this.heightM + 2;
    } else {
      // South -> North diagonal stream
      x = 1.5 + r() * (this.widthM - 3.0);
      y = this.heightM - 0.3;
      goalX = Math.max(1, Math.min(this.widthM - 1, x + (r() - 0.5) * 6));
      goalY = -2;
    }

    const id = this.nextId++;
    const desiredSpeed = 0.75 + r() * 0.75; // 0.75 - 1.5 m/s natural urban walking speed
    const dx = goalX - x;
    const dy = goalY - y;
    const d = Math.hypot(dx, dy) || 1;

    return {
      id,
      x,
      y,
      vx: (dx / d) * desiredSpeed,
      vy: (dy / d) * desiredSpeed,
      goalX,
      goalY,
      desiredSpeed,
      coatColor: COAT_PALETTE[Math.floor(r() * COAT_PALETTE.length)],
      heightM: 1.58 + r() * 0.28,
      stridePhase: r() * Math.PI * 2,
    };
  }

  public step(dtSec: number, homography: HomographyMatrix): TrackedPerson[] {
    const dt = Math.min(0.05, Math.max(0.004, dtSec));
    const n = this.agents.length;

    // O(N * k) Spatial-Hash Helbing social-force update (scales to 500+ agents @ 60fps)
    this.grid.clear();
    for (let i = 0; i < n; i++) {
      this.grid.insert(this.agents[i].x, this.agents[i].y, this.agents[i]);
    }

    for (let i = 0; i < n; i++) {
      const a = this.agents[i];
      const gx = a.goalX - a.x;
      const gy = a.goalY - a.y;
      const gd = Math.hypot(gx, gy) || 1;

      const desiredVx = (gx / gd) * a.desiredSpeed;
      const desiredVy = (gy / gd) * a.desiredSpeed;
      let fx = (desiredVx - a.vx) * 2.1;
      let fy = (desiredVy - a.vy) * 2.1;

      this.grid.queryNeighborhood(a.x, a.y, (b) => {
        if (b === a) return;
        const dx = a.x - b.x;
        const dy = a.y - b.y;
        const distSq = dx * dx + dy * dy;
        if (distSq > 2.25 || distSq < 1e-6) return;
        const dist = Math.sqrt(distSq);
        const repulse = 1.6 * Math.exp(-(dist - 0.55) / 0.32);
        fx += (dx / dist) * repulse;
        fy += (dy / dist) * repulse;
      });

      a.vx += fx * dt;
      a.vy += fy * dt;

      const speed = Math.hypot(a.vx, a.vy);
      if (speed > 1.8) {
        a.vx = (a.vx / speed) * 1.8;
        a.vy = (a.vy / speed) * 1.8;
      }

      a.x += a.vx * dt;
      a.y += a.vy * dt;
      a.stridePhase += speed * dt * 4.5;

      // Respawn at opposite border when leaving ROI (except hero #143 which loops gently)
      const outOfBounds =
        a.x < 0.1 ||
        a.x > this.widthM - 0.1 ||
        a.y < 0.1 ||
        a.y > this.heightM - 0.1;

      if (outOfBounds) {
        if (a.id === 143) {
          // Bounce hero's goal back toward the opposite quadrant so user selection stays alive
          a.x = Math.max(0.4, Math.min(this.widthM - 0.4, a.x));
          a.y = Math.max(0.4, Math.min(this.heightM - 0.4, a.y));
          a.goalX = this.widthM - a.x + (this.rng() - 0.5) * 4;
          a.goalY = this.heightM - a.y + (this.rng() - 0.5) * 4;
        } else {
          this.agents[i] = this.spawnAgent(false);
        }
      }
    }

    // Convert to TrackedPerson with perspective-projected bboxes
    return this.agents.map((a) => {
      const footImage = worldToImage(homography, { x: a.x, y: a.y });
      // Perspective scale: closer to camera (larger y) -> taller box
      const depthFactor = 0.55 + Math.max(0, Math.min(1, footImage.y)) * 0.75;
      const boxH = 0.085 * depthFactor * (a.heightM / 1.72);
      const boxW = boxH * 0.42;

      return {
        id: a.id,
        tag: formatTrackTag(a.id),
        bbox: {
          xmin: footImage.x - boxW * 0.5,
          ymin: footImage.y - boxH,
          xmax: footImage.x + boxW * 0.5,
          ymax: footImage.y,
        },
        footImage,
        worldPos: { x: a.x, y: a.y },
        worldVel: { x: a.vx, y: a.vy },
        score: 0.94,
        ageFrames: 60,
        missedFrames: 0,
      };
    });
  }

  /**
   * Renders a dark atmospheric overhead urban intersection (asphalt, crosswalk
   * zebra stripes, curb island, streetlamp glow, and perspective pedestrian figures).
   */
  public renderScene(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    homography: HomographyMatrix
  ): void {
    // 1. Dark asphalt backdrop
    const bgGrad = ctx.createLinearGradient(0, 0, 0, height);
    bgGrad.addColorStop(0, '#141517');
    bgGrad.addColorStop(0.5, '#191a1d');
    bgGrad.addColorStop(1, '#111215');
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, width, height);

    const toPx = (worldPt: Point2D): Point2D => {
      const img = worldToImage(homography, worldPt);
      return { x: img.x * width, y: img.y * height };
    };

    // 2. Subtle asphalt surface sheen & crosswalk zebra markings in metric space
    ctx.save();
    ctx.fillStyle = 'rgba(210, 206, 185, 0.075)';
    for (let s = 1.2; s < this.widthM - 1.2; s += 1.65) {
      const p1 = toPx({ x: s, y: 1.5 });
      const p2 = toPx({ x: s + 0.72, y: 1.5 });
      const p3 = toPx({ x: s + 0.72, y: 5.2 });
      const p4 = toPx({ x: s, y: 5.2 });
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.lineTo(p3.x, p3.y);
      ctx.lineTo(p4.x, p4.y);
      ctx.closePath();
      ctx.fill();
    }

    // Yellow tactile curb line near bottom-right (like Shibuya crossing)
    ctx.strokeStyle = 'rgba(180, 150, 60, 0.22)';
    ctx.lineWidth = 3;
    const c1 = toPx({ x: 0, y: this.heightM - 1.4 });
    const c2 = toPx({ x: this.widthM, y: this.heightM - 1.4 });
    ctx.beginPath();
    ctx.moveTo(c1.x, c1.y);
    ctx.lineTo(c2.x, c2.y);
    ctx.stroke();

    // Subtle upper-right subway/storefront overhang glow
    const overhangGrad = ctx.createRadialGradient(
      width * 0.72,
      height * 0.14,
      10,
      width * 0.72,
      height * 0.14,
      width * 0.28
    );
    overhangGrad.addColorStop(0, 'rgba(180, 215, 205, 0.16)');
    overhangGrad.addColorStop(0.5, 'rgba(140, 175, 165, 0.05)');
    overhangGrad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = overhangGrad;
    ctx.fillRect(0, 0, width, height);

    // 3. Draw pedestrians sorted back-to-front by Y for natural perspective overlap
    const sorted = [...this.agents].sort((a, b) => a.y - b.y);
    for (const a of sorted) {
      const foot = toPx({ x: a.x, y: a.y });
      const depth = 0.55 + Math.max(0, Math.min(1, foot.y / height)) * 0.8;
      const bodyH = height * 0.068 * depth * (a.heightM / 1.72);
      const bodyW = bodyH * 0.36;

      // Soft ground cast shadow
      ctx.fillStyle = 'rgba(0, 0, 0, 0.48)';
      ctx.beginPath();
      ctx.ellipse(
        foot.x + bodyW * 0.28,
        foot.y + 1,
        bodyW * 0.65,
        bodyW * 0.28,
        0.15,
        0,
        Math.PI * 2
      );
      ctx.fill();

      // Animated stride legs
      const stride = Math.sin(a.stridePhase) * bodyW * 0.32;
      ctx.strokeStyle = '#0c0e12';
      ctx.lineWidth = Math.max(2, bodyW * 0.24);
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(foot.x - bodyW * 0.16, foot.y - bodyH * 0.35);
      ctx.lineTo(foot.x - bodyW * 0.18 + stride, foot.y);
      ctx.moveTo(foot.x + bodyW * 0.16, foot.y - bodyH * 0.35);
      ctx.lineTo(foot.x + bodyW * 0.18 - stride, foot.y);
      ctx.stroke();

      // Torso / jacket silhouette
      ctx.fillStyle = a.coatColor;
      ctx.beginPath();
      ctx.roundRect(
        foot.x - bodyW * 0.5,
        foot.y - bodyH * 0.84,
        bodyW,
        bodyH * 0.54,
        bodyW * 0.32
      );
      ctx.fill();

      // Subtle top-down shoulder highlight
      ctx.fillStyle = 'rgba(255, 255, 255, 0.08)';
      ctx.beginPath();
      ctx.ellipse(
        foot.x,
        foot.y - bodyH * 0.8,
        bodyW * 0.44,
        bodyW * 0.18,
        0,
        0,
        Math.PI * 2
      );
      ctx.fill();

      // Head
      ctx.fillStyle = '#0f1116';
      ctx.beginPath();
      ctx.arc(foot.x, foot.y - bodyH * 0.92, bodyW * 0.27, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }
}
