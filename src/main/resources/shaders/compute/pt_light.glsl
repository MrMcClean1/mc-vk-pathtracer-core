// Shared by both path tracers: sky, sun, moon, clouds, torch light, the bounce, and main().
// The file that includes this provides how rays find things:
//   Hit traceRay(o, d, maxT, primary)  nearest hit (primary = camera ray: also note the water surface)
//   Hit traceShadow(o, d, maxT)        anything in the way? (may stop at the first hit)
//   void storeGeom(px, geom)           where the geometry picture goes

// ---------------------------------------------------------------- sky and sun
// Sunlight fades and reddens as it passes through more air near the horizon.
float sunUp() { return smoothstep(-0.03, 0.18, uSunDir.y); }
float moonUp() { return smoothstep(-0.03, 0.30, -uSunDir.y); }

vec3 sunLight() {
    vec3 tint = mix(vec3(1.0, 0.45, 0.20), vec3(1.0, 0.92, 0.80), smoothstep(0.0, 0.25, uSunDir.y));
    return tint * 3.0 * sunUp() * (1.0 - 0.8 * uRain);
}
vec3 moonLight() { return vec3(0.55, 0.65, 1.0) * uMoon * moonUp() * (1.0 - 0.8 * uRain); }

// Physical Rayleigh + Mie atmospheric sky dome for Cinematic mode (linear HDR).
vec3 cinematicSkyBase(vec3 d) {
    float up = clamp(d.y, 0.0, 1.0);
    float sunH = clamp(uSunDir.y, -0.35, 1.0);
    float day = smoothstep(-0.10, 0.25, sunH);
    float sunset = smoothstep(-0.12, 0.06, sunH) * (1.0 - smoothstep(0.06, 0.34, sunH));

    // Clear daylight: deep azure zenith fading to misty powder-blue horizon
    vec3 dayZenith  = vec3(0.065, 0.215, 0.58);
    vec3 dayHorizon = vec3(0.50, 0.68, 0.88);
    vec3 sunZenith  = vec3(0.045, 0.095, 0.28);
    vec3 sunHorizon = vec3(0.95, 0.42, 0.18);
    vec3 nightZen   = vec3(0.004, 0.009, 0.026);
    vec3 nightHor   = vec3(0.015, 0.025, 0.052);

    vec3 zenith  = mix(nightZen, mix(dayZenith, sunZenith, sunset * 0.85), day);
    vec3 horizon = mix(nightHor, mix(dayHorizon, sunHorizon, sunset * 0.90), day);

    float hFade = pow(1.0 - up, 3.2);
    vec3 col = mix(zenith, horizon, hFade);

    // Mie forward scattering glow around the sun
    float ds = max(dot(d, uSunDir), 0.0);
    vec3 mieTint = mix(vec3(1.0, 0.42, 0.14), vec3(1.0, 0.94, 0.84), smoothstep(-0.02, 0.32, sunH));
    float mie = (pow(ds, 6.0) * 0.28 + pow(ds, 48.0) * 0.55) * smoothstep(-0.12, 0.08, sunH) * (1.0 - 0.78 * uRain);
    col += mieTint * mie * (0.45 + 0.55 * hFade);

    // Overcast / rain dome: bright pale silvery-grey sky matching Derivative's rainy atmosphere
    vec3 overcastZen = mix(vec3(0.012, 0.015, 0.024), vec3(0.36, 0.40, 0.45), day);
    vec3 overcastHor = mix(vec3(0.022, 0.026, 0.036), vec3(0.56, 0.60, 0.65), day);
    vec3 overcast = mix(overcastZen, overcastHor, pow(1.0 - up, 1.8));
    col = mix(col, overcast, clamp(uRain * 0.92, 0.0, 0.92));

    if (d.y < 0.0) col = mix(col, horizon * 0.96, smoothstep(0.0, -0.22, d.y));
    return col;
}

// 3D volumetric cumulus cloud slab with Beer-Lambert self-shadowing and silver-lining scatter (zero scene rays).
void volumetricClouds(vec3 roW, vec3 d, inout vec3 skyCol) {
    if (d.y < 0.015) return;
    float y0 = max(uCloud.x + 12.0, 136.0);
    float y1 = y0 + 44.0;
    float t0 = (y0 - roW.y) / d.y;
    float t1 = (y1 - roW.y) / d.y;
    if (t1 < 0.0) return;
    t0 = max(t0, 0.0);
    if (t0 > 1800.0) return;
    t1 = min(t1, t0 + 420.0);

    const int STEPS = 10;
    float dt = (t1 - t0) / float(STEPS);
    // Deterministic midpoint march: outSkyFog is not temporally denoised, so never use per-frame rnd() here
    float t = t0 + dt * 0.5;

    float sunH = clamp(uSunDir.y, -0.2, 1.0);
    float day = smoothstep(-0.08, 0.22, sunH);
    vec3 lDir = sunH > -0.05 ? uSunDir : -uSunDir;
    float cosTheta = dot(d, lDir);
    // Henyey-Greenstein forward scattering for bright silver-white sunlit rims
    const float g = 0.62;
    float hg = (1.0 - g * g) / (4.0 * PI * pow(1.0 + g * g - 2.0 * g * cosTheta, 1.5));
    float phase = mix(0.28, 1.0, clamp(hg * 0.85, 0.0, 2.2));

    vec3 sunCol = mix(vec3(0.08, 0.12, 0.22), mix(vec3(1.15, 0.52, 0.22), vec3(1.15, 1.10, 1.02), smoothstep(0.0, 0.32, sunH)), day);
    sunCol = mix(sunCol, vec3(0.58, 0.62, 0.66) * max(day, 0.08), uRain * 0.85);
    vec3 ambTop = mix(vec3(0.014, 0.022, 0.045), vec3(0.55, 0.66, 0.82), day);
    vec3 ambBot = mix(vec3(0.008, 0.012, 0.024), vec3(0.24, 0.30, 0.38), day);
    ambTop = mix(ambTop, vec3(0.45, 0.49, 0.54) * max(day, 0.08), uRain * 0.8);
    ambBot = mix(ambBot, vec3(0.22, 0.25, 0.29) * max(day, 0.08), uRain * 0.8);

    vec3 accum = vec3(0.0);
    float trans = 1.0;
    for (int i = 0; i < STEPS; i++) {
        vec3 pos = roW + d * t;
        float den = cloudDensity(pos, y0, y1, uRain);
        if (den > 0.004) {
            float hFrac = clamp((pos.y - y0) / (y1 - y0), 0.0, 1.0);
            float denSun = cloudDensity(pos + lDir * 14.0, y0, y1, uRain) + 0.5 * cloudDensity(pos + lDir * 30.0, y0, y1, uRain);
            float beer = exp(-denSun * 2.5);
            float powder = 1.0 - 0.65 * exp(-den * 4.5);
            vec3 directC = sunCol * (beer * powder * (0.45 + 0.95 * phase));
            vec3 ambC = mix(ambBot, ambTop, smoothstep(0.0, 0.85, hFrac));
            vec3 sampleCol = directC + ambC;
            float alpha = 1.0 - exp(-den * dt * 0.048);
            accum += trans * sampleCol * alpha;
            trans *= 1.0 - alpha;
            if (trans < 0.03) break;
        }
        t += dt;
    }
    float distFade = exp(-t0 / 1300.0) * smoothstep(0.015, 0.085, d.y);
    float cloudAlpha = (1.0 - trans) * distFade;
    if (cloudAlpha > 1e-4) {
        vec3 cloudCol = accum / max(1.0 - trans, 1e-4);
        skyCol = mix(skyCol, cloudCol, cloudAlpha);
    }
}

vec3 skyRadiance(vec3 d) {
    if (fxOn(FX_CINEMATIC_SKY)) return cinematicSkyBase(d);
    float up = clamp(d.y, 0.0, 1.0);
    vec3 col = mix(uFogColor, uSkyColor, pow(up, 0.5));
    // Beta's sunrise/sunset glow: strongest on the horizon toward the sun
    float towardSun = max(dot(normalize(vec3(d.x, 0.0, d.z) + 1e-6), normalize(vec3(uSunDir.x, 0.0, uSunDir.z) + 1e-6)), 0.0);
    float glow = uSunrise.a * pow(towardSun, 3.0) * (1.0 - smoothstep(0.0, 0.6, abs(d.y))) * 0.8;
    col = mix(col, uSunrise.rgb, glow);
    return srgbToLinear(col);
}

// What a camera ray sees when it misses everything: sky, sun, moon, stars, and volumetric clouds in Cinematic mode.
vec3 skyView(vec3 d) {
    if (fxOn(FX_CINEMATIC_SKY)) {
        vec3 col = cinematicSkyBase(d);
        float ds = dot(d, uSunDir);
        float vis = smoothstep(-0.08, 0.05, uSunDir.y) * (1.0 - uRain * 0.92);
        if (ds > 0.0 && vis > 0.0) {
            // Soft round atmospheric sun disc + glowing glare (feeds HDR bloom)
            float disc = smoothstep(0.9988, 0.9996, ds);
            float glare = pow(ds, 180.0) * 1.4 + pow(ds, 24.0) * 0.25;
            vec3 sunTint = mix(vec3(1.0, 0.48, 0.18), vec3(1.0, 0.96, 0.88), smoothstep(0.0, 0.30, uSunDir.y));
            col += sunTint * (disc * 7.0 + glare) * vis;
        }
        float mVis = smoothstep(-0.08, 0.05, -uSunDir.y) * (1.0 - uRain * 0.9);
        if (ds < 0.0 && mVis > 0.0) {
            float mDisc = smoothstep(0.9992, 0.9997, -ds);
            float mHalo = pow(-ds, 90.0) * 0.18;
            col += vec3(0.75, 0.84, 1.0) * (mDisc * 2.2 + mHalo) * mVis;
        }
        if (d.y > 0.02) {
            vec3 g = floor(d * 340.0);
            uint hsh = pcg(uint(int(g.x) * 73856093) ^ uint(int(g.y) * 19349663) ^ uint(int(g.z) * 83492791));
            if ((hsh & 1023u) < 2u) col += vec3(0.55, 0.68, 0.95) * (1.0 - uDaylight) * (1.0 - uRain) * smoothstep(0.02, 0.25, d.y);
        }
        volumetricClouds(vec3(uCamBlock) + uCamFrac, d, col);
        return col;
    }
    vec3 col = skyRadiance(d);
    // Beta draws the sun as a square 30 units wide at 100 units away
    vec3 s = uSunDir;
    vec3 a = normalize(cross(abs(s.y) < 0.99 ? vec3(0, 1, 0) : vec3(1, 0, 0), s));
    vec3 b = cross(s, a);
    float ds = dot(d, s);
    if (ds > 0.0) {
        vec2 q = vec2(dot(d, a), dot(d, b)) / ds;
        // sized and coloured to match Beta's sun texture on screen (visible core ~0.08 of the distance)
        float core = 1.0 - smoothstep(0.075, 0.085, max(abs(q.x), abs(q.y)));
        float halo = 1.0 - smoothstep(0.0, 0.25, max(abs(q.x), abs(q.y)));
        float vis = smoothstep(-0.15, 0.0, s.y) * (1.0 - uRain); // drawn whenever it's above the horizon, like Beta
        col += (core * vec3(1.0, 0.92, 0.6) * 1.2 + halo * halo * vec3(1.0, 0.8, 0.5) * 0.35) * vis;
    } else if (ds < 0.0) {
        vec2 q = vec2(dot(d, a), dot(d, b)) / -ds;
        float moon = 1.0 - smoothstep(0.045, 0.055, max(abs(q.x), abs(q.y)));
        col += moon * vec3(0.85, 0.9, 1.0) * 1.2 * smoothstep(-0.15, 0.0, -s.y) * (1.0 - uRain);
    }
    // stars, fading in as the daylight goes
    if (d.y > 0.0) {
        vec3 g = floor(d * 300.0);
        uint hsh = pcg(uint(int(g.x) * 73856093) ^ uint(int(g.y) * 19349663) ^ uint(int(g.z) * 83492791));
        if ((hsh & 1023u) < 2u) col += vec3(0.6) * (1.0 - uDaylight) * (1.0 - uRain);
    }
    return col;
}

// Direction inside a cone around 'axis' (soft shadows from a sun of non-zero size).
vec3 coneSample(vec3 axis, float cosMax) {
    float u = rnd(), v = rnd();
    float cosT = mix(1.0, cosMax, u);
    float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
    float phi = 2.0 * PI * v;
    vec3 a = normalize(cross(abs(axis.y) < 0.99 ? vec3(0, 1, 0) : vec3(1, 0, 0), axis));
    vec3 b = cross(axis, a);
    return normalize(a * cos(phi) * sinT + b * sin(phi) * sinT + axis * cosT);
}
vec3 cosineSample(vec3 n) {
    float u = rnd(), v = rnd();
    float r = sqrt(u), phi = 2.0 * PI * v;
    vec3 a = normalize(cross(abs(n.y) < 0.99 ? vec3(0, 1, 0) : vec3(1, 0, 0), n));
    vec3 b = cross(n, a);
    return normalize(a * r * cos(phi) + b * r * sin(phi) + n * sqrt(max(0.0, 1.0 - u)));
}

// How much cloud is between point p (relative to uCamBlock) and the sky along direction l: 0 = clear, 1 = cloud.
float cloudCover(vec3 p, vec3 l) {
    if (uCloudShadow <= 0.0 || l.y < 0.02) return 0.0;
    vec3 w = p + vec3(uCamBlock);
    if (fxOn(FX_CINEMATIC_SKY)) {
        float y0 = max(uCloud.x + 12.0, 136.0);
        float yMid = y0 + 14.0;
        if (w.y >= yMid) return 0.0;
        vec3 c = w + l * ((yMid - w.y) / l.y);
        return clamp(cloudDensity(c, y0, y0 + 44.0, uRain) * 1.5, 0.0, 1.0);
    }
    if (w.y >= uCloud.x) return 0.0;               // above the clouds
    vec3 c = w + l * ((uCloud.x - w.y) / l.y);     // where the ray crosses the cloud sheet
    vec2 texel = (vec2(c.x + uCloud.y, c.z)) * uCloud.z + vec2(0.0, uCloud.w);
    ivec2 px = ivec2(floor(mod(texel, 256.0)));
    return texelFetch(uClouds, px, 0).a > 0.5 ? 1.0 : 0.0;
}

// Direct light from the sun or moon at point p (relative to uCamBlock) with normal n. soft: the ray goes to a random
// point of a sun about 1 degree across (soft but defined shadows); otherwise straight at its centre (steady light,
// for reflections and the later bounces, which aren't denoised or don't need the softness).
vec3 sunAt(vec3 p, vec3 n, float maxT, bool soft, bool isPlant) {
    vec3 result = vec3(0.0);
    bool day = uSunDir.y > -0.1;
    vec3 dir = day ? uSunDir : -uSunDir;
    vec3 light = day ? sunLight() : moonLight();
    float cosN = dot(n, dir);
    if (cosN > 0.0 && max(light.r, light.b) > 0.0) {
        vec3 l = soft ? coneSample(dir, 0.99985) : dir;
        // Cross-quad plants have synthetic vertical normal (0,1,0) parallel to their vertical quad:
        // offset along the outgoing ray direction l so sunlit/backlit grass never self-intersects!
        vec3 ro = isPlant ? (p + l * 0.018) : (p + n * 1e-3);
        Hit s = traceShadow(ro, l, maxT);
        // "In between" sunset look: with the sun low, a real sun barely lights flat ground
        // (cos 78 deg = 0.2), while Beta keeps it at full daylight. Flattening the angle
        // falloff while the sun is low lifts that 0.2 to ~0.46; at midday it's untouched.
        float k = day ? mix(uLowSunK, 1.0, smoothstep(0.1, 0.5, uSunDir.y)) : 1.0;
        if (!s.hit) result = light * s.transmit * pow(cosN, k) * (1.0 - uCloudShadow * cloudCover(p, l));
    }
    return result;
}
vec3 sunAndMoon(vec3 p, vec3 n, float maxT, bool isPlant) { return sunAt(p, n, maxT, true, isPlant); }
vec3 sunAndMoon(vec3 p, vec3 n, float maxT) { return sunAt(p, n, maxT, true, false); }

// Light from one torch / lava / glowstone block, picked from the light list.
// The list is sorted nearest-first, and candidates are drawn with a strong bias toward
// the start of it (index = N * u^3), so the torch next to you is tried far more often
// than lava 60 blocks away. Among 8 candidates, one is kept in proportion to how much
// light it would deliver here (resampled importance sampling), then a shadow ray checks it.
float pickProb(int k, int n) { // probability that index k comes out of floor(n * u^3)
    float a = pow(float(k + 1) / float(n), 1.0 / 3.0);
    float b = pow(float(k) / float(n), 1.0 / 3.0);
    return max(a - b, 1e-6);
}

// ReSTIR-style stratified 16-candidate RIS with unbiased weight clamping (eliminates cave/torch fireflies at 1 spp).
vec3 blockLights(vec3 p, vec3 n, bool isPlant) {
    if (uLightCount <= 0) return vec3(0.0);
    const int M = 16;
    float wSum = 0.0;
    vec3 chosenPos = vec3(0.0), chosenCol = vec3(0.0);
    float chosenPHat = 0.0;
    for (int i = 0; i < M; i++) {
        // Stratified across [0,1) so near torches and mid-range modded emissives both get guaranteed coverage
        float u = (float(i) + rnd()) / float(M);
        int k = min(int(float(uLightCount) * u * u * u), uLightCount - 1);
        vec4 L = lights[k];
        vec3 lp = L.xyz + vec3(0.3 + 0.4 * rnd(), 0.2 + 0.5 * rnd(), 0.3 + 0.4 * rnd());
        vec3 toL = lp - p;
        float d2 = max(dot(toL, toL), 0.25);
        vec3 col = emission(uint(L.w));
        float cosN = max(dot(n, toL * inversesqrt(d2)), 0.0);
        float pHat = dot(col, vec3(0.3, 0.6, 0.1)) * cosN / (d2 + 1.0);
        float w = pHat / pickProb(k, uLightCount);
        wSum += w;
        if (w > 0.0 && rnd() * wSum < w) { chosenPos = lp; chosenCol = col; chosenPHat = pHat; }
    }
    if (chosenPHat <= 0.0) return vec3(0.0);
    vec3 toL = chosenPos - p;
    float dist = length(toL);
    vec3 l = toL / dist;
    vec3 contrib = chosenCol * max(dot(n, l), 0.0) / (max(dist * dist, 0.25) + 1.0);
    vec3 ro = isPlant ? (p + l * 0.018) : (p + n * 1e-3);
    Hit s = traceShadow(ro, l, max(dist - 0.6, 0.0)); // stop a little short of the light block itself
    if (s.hit) return vec3(0.0);
    float W = min((wSum / float(M)) / chosenPHat, 12.0);
    return contrib * s.transmit * W;
}
vec3 blockLights(vec3 p, vec3 n) { return blockLights(p, n, false); }

// M9: steady light for reflections. A mirror shows its reflection sharp and undenoised, so the light at
// the reflected spot must not flicker: the sun without the soft-shadow jitter, and the two torches (of the 16
// nearest) that give the most there, each with a shadow ray, instead of a random pick.
vec3 sunSteady(vec3 p, vec3 n, bool isPlant) { return sunAt(p, n, 128.0, false, isPlant); }
vec3 lightsSteady(vec3 p, vec3 n, bool isPlant) {
    int best[2] = int[](-1, -1);
    float bw[2] = float[](0.0, 0.0);
    for (int k = 0; k < min(uLightCount, 16); k++) {
        vec4 L = lights[k];
        vec3 toL = L.xyz + vec3(0.5, 0.45, 0.5) - p;
        float d2 = max(dot(toL, toL), 0.25);
        float w = dot(emission(uint(L.w)), vec3(0.3, 0.6, 0.1)) * max(dot(n, toL * inversesqrt(d2)), 0.0) / (d2 + 1.0);
        if (w > bw[0]) { bw[1] = bw[0]; best[1] = best[0]; bw[0] = w; best[0] = k; }
        else if (w > bw[1]) { bw[1] = w; best[1] = k; }
    }
    vec3 sum = vec3(0.0);
    int nb = best[1] >= 0 ? 2 : best[0] >= 0 ? 1 : 0; // not a fixed 2: a loop the compiler unrolls inlines its tracer twice
    for (int j = 0; j < nb; j++) {
        // a torch too far away to show in a reflection isn't worth a shadow ray (most of the cost at noon)
        if (best[j] < 0 || bw[j] < 0.004) continue;
        vec4 L = lights[best[j]];
        vec3 toL = L.xyz + vec3(0.5, 0.45, 0.5) - p;
        float dist = length(toL);
        vec3 l = toL / dist;
        vec3 ro = isPlant ? (p + l * 0.018) : (p + n * 1e-3);
        Hit s = traceShadow(ro, l, max(dist - 0.6, 0.0));
        if (!s.hit) sum += emission(uint(L.w)) * max(dot(n, l), 0.0) / (max(dist * dist, 0.25) + 1.0) * s.transmit;
    }
    return sum;
}

// The bounces (Bounces: 1 to 3), one ray each: sky light, or the glow and sunlight on whatever it hits, then the next
// bounce from there. Lights up rooms and caves the way light spills round corners. Ray lengths 96, 48, 32 blocks; the
// first bounce's sun ray is soft, the later ones steady. One loop, so the tracer is inlined once for all the bounces
// (one function per bounce made the OpenGL shader too big for NVIDIA's compiler: "too many instructions").
vec3 bounceLight(vec3 p, vec3 n, bool isPlant) {
    gSolidLeaves = true; // the bounces and their sun rays: leaves as solid blocks
    vec3 total = vec3(0.0), through = vec3(1.0); // light gathered so far, and what the surfaces so far pass on
    int levels = (uDebugMask & 4) != 0 ? 0 : clamp(uBounces, 1, 3);
    bool curPlant = isPlant;
    for (int lvl = 0; lvl < levels; lvl++) {
        vec3 dir = cosineSample(n);
        vec3 ro = curPlant ? (p + dir * 0.018) : (p + n * 1e-3);
        Hit b = traceRay(ro, dir, lvl == 0 ? 96.0 : lvl == 1 ? 48.0 : 32.0, false);
        if (!b.hit) {
            // Beta's sky blue is very saturated; as light on the ground it reads too blue
            // (grey-blue sand at sunset), so the light it casts is partly desaturated.
            vec3 sky = skyRadiance(dir);
            sky = mix(vec3(dot(sky, vec3(0.2126, 0.7152, 0.0722))), sky, uSkySat);
            sky *= (0.25 + 0.75 * uDaylight) * mix(1.0, uSkyFill, uDaylight) * b.transmit;
            if (lvl == 0) sky *= 1.0 - 0.4 * uCloudShadow * cloudCover(p, dir); // clouds dim the sky light a little too
            total += through * sky;
            break;
        }
        vec3 bp = ro + dir * b.t, bn = b.n;
        if (!b.plant && dot(bn, dir) > 0.0) bn = -bn;
        vec3 sun = lvl > 0 || (uDebugMask & 8) == 0 ? sunAt(bp, bn, 128.0, lvl == 0, b.plant) : vec3(0.0);
        total += through * (emission(b.id) * b.albedo * 1.5 * b.glow + b.albedo * sun) * b.transmit;
        through *= b.albedo * b.transmit;
        p = bp; n = bn; curPlant = b.plant;
    }
    gSolidLeaves = false;
    return total;
}
vec3 bounceLight(vec3 p, vec3 n) { return bounceLight(p, n, false); }

#ifdef PT_PROBE
// Light probes (OpenGL only), one 64-thread group each, every sample a different direction:
//   group 0: the light reaching the player's hand (Beta draws the hand in its colour, PathTracer.handLight)
//   groups 1..: a 16 x 8 x 16 grid of points 2 blocks apart around the camera, for particles and rain
//   (PathTracer.lightAt). w = 1 if the point is in the open, 0 inside a solid block (ignored).
shared vec3 probeSum[64];
void probeMain() {
    uint g = gl_WorkGroupID.x, i = gl_LocalInvocationIndex;
    rngState = pcg(i * 9781u + g * 7919u + uint(uFrame) * 6271u) | 1u;
    vec3 p, n;
    float open = 1.0;
    if (g == 0u) {
        p = uCamFrac + uProbeOffset; n = uProbeNormal;
    } else {
        uint c = g - 1u;
        p = uGridOrigin + (vec3(c % 16u, (c / 16u) % 8u, c / 128u) + 0.5) * 2.0;
        // any direction: a speck of smoke or a raindrop is lit from all around
        float z = rnd() * 2.0 - 1.0, a = rnd() * 2.0 * PI, r = sqrt(max(0.0, 1.0 - z * z));
        n = vec3(r * cos(a), z, r * sin(a));
        uint v = voxel(ivec3(floor(p)));
        if ((v & 4095u) != 0u && (blockInfo[((v & 4095u) * 16u + (v >> 12u)) * 9u] & 15u) == CUBE) open = 0.0;
    }
    probeSum[i] = open > 0.0 ? sunAndMoon(p, n, 256.0) + blockLights(p, n) + bounceLight(p, n) + vec3(uAmbient) : vec3(0.0);
    barrier();
    if (i == 0u) {
        vec3 sum = vec3(0.0);
        for (int k = 0; k < 64; k++) sum += probeSum[k];
        probeOut[g] = vec4(sum / 64.0, open);
    }
}
#endif

// M9: what a reflection ray sees: the sky (with the sun), or the surface it hits lit by the sun, nearby
// torches and a rough share of sky light (no bounce of its own, to keep it cheap and steady).
vec3 reflectedLight(vec3 p, vec3 r) {
    Hit b = traceRay(p, r, 192.0, false);
    if (!b.hit) return skyView(r) * b.transmit;
    vec3 bp = p + r * b.t, bn = b.n;
    if (!b.plant && dot(bn, r) > 0.0) bn = -bn;
    vec3 sky = skyRadiance(vec3(0, 1, 0)) * (0.25 + 0.75 * uDaylight) * mix(1.0, uSkyFill, uDaylight) * 0.6;
    vec3 L = sunSteady(bp, bn, b.plant) + lightsSteady(bp, bn, b.plant) + sky + vec3(uAmbient);
    vec3 glow = emission(b.id) * b.albedo * 1.5 * b.glow;
    if (b.id == 10u || b.id == 11u) return b.albedo * uLavaGlow * b.transmit; // lava: only its own glow
    return (b.albedo * L + glow) * b.transmit;
}

// M9 LabPBR: one texel of a PBR map, same tile and position as the colour texture
vec4 pbrTexel(sampler2D s, uint tile, vec2 uv) {
    int ts = max(textureSize(s, 0).x / int(GRID_COLS), 1);
    ivec2 t = ivec2(int(tile & (GRID_COLS - 1u)), int(tile >> GRID_SHIFT)) * ts;
    return texelFetch(s, t + clamp(ivec2(floor(uv * float(ts))), ivec2(0), ivec2(ts - 1)), 0);
}
// The texture's right (T) and down (B) directions on a block face, as faceUV lays textures out.
bool faceFrame(vec3 n, out vec3 T, out vec3 B) {
    vec3 a = abs(n);
    T = vec3(1, 0, 0); B = vec3(0, -1, 0);
    if (max(a.x, max(a.y, a.z)) < 0.99) return false;    // plants and tilted parts: no bump
    if (a.y > 0.99) { T = vec3(1, 0, 0); B = vec3(0, 0, 1); }
    else if (n.z < 0.0 && a.z > 0.99) T = vec3(-1, 0, 0);
    else if (a.z > 0.99) T = vec3(1, 0, 0);
    else if (n.x < 0.0) T = vec3(0, 0, 1);
    else T = vec3(0, 0, -1);
    return true;
}

// A direction near the mirror direction r, spread by roughness (cheap glossy lobe), kept above the surface.
vec3 glossy(vec3 r, vec3 n, float rough) {
    if (rough <= 0.0) return r;
    float z = rnd() * 2.0 - 1.0, a = rnd() * 2.0 * PI, s = sqrt(max(0.0, 1.0 - z * z));
    vec3 g = normalize(r + rough * vec3(s * cos(a), z, s * sin(a)));
    return dot(g, n) > 0.0 ? g : r;
}

// Effects: what rain can wet (not water, lava, glass, ice or snow, which have their own look)
bool wettable(uint id) {
    return id != 0u && id != 8u && id != 9u && id != 10u && id != 11u && id != 20u && id != 78u && id != 79u && id != 80u;
}

// Effects: god rays. Sunlight scattered toward the camera by the air along the ray, from the parts of the
// ray the sun reaches (vis: the share of 1 to 4 jittered points along it that see the sun): shafts through leaves and gaps.
vec3 godRays(vec3 d, float tEnd, float vis) {
    float c = dot(d, uSunDir);
    const float g = 0.6;
    float phase = (1.0 - g * g) / (4.0 * PI * pow(1.0 + g * g - 2.0 * g * c, 1.5)); // forward scattering: brightest toward the sun
    return sunLight() * vis * phase * 0.006 * tEnd;
}

#ifndef PT_PIXEL_ID
#define PT_PIXEL_ID gl_GlobalInvocationID.xy
#endif
void main() {
#ifdef PT_PROBE
    if (uProbeOnly != 0) { probeMain(); return; }
#endif
    ivec2 px = ivec2(PT_PIXEL_ID);
    if (px.x >= uResolution.x || px.y >= uResolution.y) return;
    rngState = pcg(uint(px.x) * 1973u + uint(px.y) * 9277u + uint(uFrame) * 26699u) | 1u;

    vec2 ndc = (vec2(px) + 0.5 + uJitter) / vec2(uResolution) * 2.0 - 1.0;
    float aspect = float(uResolution.x) / float(uResolution.y);
    vec3 d = normalize(uCamForward + ndc.x * uTanHalfFov * aspect * uCamRight + ndc.y * uTanHalfFov * uCamUp);
    // photo mode's depth of field (uDof: lens radius, focus distance in blocks; radius 0 = a pinhole, all sharp): the ray
    // starts somewhere on the lens and passes through this pixel's spot on the plane in focus
    vec3 camO = uCamFrac;
    if (uDof.x > 0.0) {
        vec3 fp = d * (uDof.y / max(dot(d, uCamForward), 0.05));
        float lr = uDof.x * sqrt(rnd()), la = 6.2831853 * rnd();
        vec3 lo = (cos(la) * uCamRight + sin(la) * uCamUp) * lr;
        camO = uCamFrac + lo;
        d = normalize(fp - lo);
    }

    Hit h = traceRay(camO, d, uMaxDist, true);
#ifdef PT_SER
    // SER: regroup the pixels by what the camera ray hit (sky, a mob, or the block type) before the bounces
    reorderThreadNV(!h.hit ? 0u : h.ent != 0u ? 1u : 2u + h.id % 126u, 7u);
#endif

    // Effects: their extra shadow rays all go through one loop. The tracer is inlined wherever it's called, so
    // every new call site makes the shader much bigger (slower to build, more registers): one site for all.
    //   wet surfaces: is the spot open to the sky?  snow sparkle: does a glinting texel see the sun?
    //   god rays: which of 4 points along the camera ray see the sun?
    // No arrays of rays: they cost registers for every pixel (11 of them made every frame 30-60% slower on an RX
    // 7900 XT). Each ray is worked out inside the loop from a few values, and the answers are bits in fxHits.
    int fxN = 0, iWet = -1, iSpark = -1, iGod = -1, godN = 0;
    float sparkle = 0.0, godEnd = 0.0, jit = 0.0;
    vec3 hp = camO + d * h.t, hn = !h.plant && dot(h.n, d) > 0.0 ? -h.n : h.n;
    if (h.hit && fxOn(FX_WET) && uWet > 0.01 && h.ent == 0u && wettable(h.id)) { iWet = fxN; fxN++; }
    if (h.hit && fxOn(FX_SPARKLE) && (h.id == 78u || h.id == 79u || h.id == 80u) && hn.y > 0.5 && uSunDir.y > 0.02) {
        // a few texels of snow and ice, each its own slightly tilted mirror
        ivec3 sc = ivec3(floor((hp + vec3(uCamBlock)) * 16.0));
        uint hs = pcg(uint(sc.x) * 73856093u ^ uint(sc.y) * 19349663u ^ uint(sc.z) * 83492791u);
        if ((hs & 255u) < 16u) {
            vec3 jn = normalize(hn + vec3(float((hs >> 8) & 255u) / 127.5 - 1.0, 0.0, float((hs >> 16) & 255u) / 127.5 - 1.0) * 0.45);
            sparkle = pow(max(dot(reflect(d, jn), uSunDir), 0.0), 150.0);
            if (sparkle > 0.02) { iSpark = fxN; fxN++; }
        }
    }
    if (fxOn(FX_GODRAYS) && uSunDir.y > 0.02) {
        // two points along every ray. Sky pixels bypass the temporal denoiser, so use deterministic spatial noise there
        godN = 2;
        godEnd = min(h.hit ? h.t : uMaxDist, 40.0);
        jit = h.hit ? rnd() : fract(52.9829189 * fract(dot(vec2(px), vec2(0.06711056, 0.00583715))));
        iGod = fxN; fxN += godN;
    }
    // the first see-through surface the camera ray went through (water, ice, an Aether cloud): is it under open sky
    // (three rays: up, and up at 45 degrees toward the camera and away from it), does it see the sun, and does it see
    // the brightest light block near it? (A shadow ray called anywhere else in main() turned these surfaces black:
    // one call site for every extra ray.)
    int iWSky = -1, iWSun = -1, iWTorch = -1;
    vec3 wsn = vec3(0.0, 1.0, 0.0), wsp = vec3(0.0), wTorch = vec3(0.0), wTorchL = vec3(0.0, 1.0, 0.0);
    vec2 hz = vec2(0.0, 1.0);
    float wTorchT = 0.0;
    if (h.water) {
        wsn = dot(h.waterN, d) > 0.0 ? -h.waterN : h.waterN;
        wsp = camO + d * h.waterT + wsn * 0.02;
        hz = normalize(vec2(d.x, d.z) + vec2(1e-5));
        iWSky = fxN; fxN += 3;
        if (uSunDir.y > 0.0 && dot(wsn, uSunDir) > 0.0) { iWSun = fxN; fxN++; }
        int bk = -1; float bw = 0.0;
        for (int k = 0; k < min(uLightCount, 16); k++) {
            vec3 toL = lights[k].xyz + vec3(0.5, 0.45, 0.5) - wsp;
            float d2 = max(dot(toL, toL), 0.25);
            float w = dot(emission(uint(lights[k].w)), vec3(0.3, 0.6, 0.1)) * max(dot(wsn, toL * inversesqrt(d2)), 0.0) / (d2 + 1.0);
            if (w > bw) { bw = w; bk = k; }
        }
        if (bk >= 0 && bw > 0.004) {
            vec3 toL = lights[bk].xyz + vec3(0.5, 0.45, 0.5) - wsp;
            float dist = length(toL);
            wTorchL = toL / dist;
            wTorchT = max(dist - 0.6, 0.0);
            wTorch = emission(uint(lights[bk].w)) * max(dot(wsn, wTorchL), 0.0) / (max(dist * dist, 0.25) + 1.0);
            iWTorch = fxN; fxN++;
        }
    }
    // wet sky check, sparkle and god rays see leaves as solid blocks; the see-through surface's rays (from iWSky on)
    // see Fancy leaves, so water under a tree isn't taken for water in a cave
    uint fxHits = 0u;
    for (int i = 0; i < fxN; i++) {
        vec3 ro = wsp, rd = uSunDir;
        float rt = 128.0;
        if (i == iWet) { ro = hp + hn * 1e-3; rd = vec3(0.0, 1.0, 0.0); }
        else if (i == iSpark) { ro = hp + hn * 1e-3; }
        else if (iGod >= 0 && i >= iGod && i < iGod + godN) { ro = camO + d * (godEnd * (float(i - iGod) + jit) / float(godN)); rt = 64.0; }
        else if (i == iWSky) rd = vec3(0.0, 1.0, 0.0);
        else if (i == iWSky + 1) { rd = normalize(vec3(-hz.x, 1.0, -hz.y)); rt = 64.0; }
        else if (i == iWSky + 2) { rd = normalize(vec3(hz.x, 1.0, hz.y)); rt = 64.0; }
        else if (i == iWTorch) { rd = wTorchL; rt = wTorchT; }
        gSolidLeaves = iWSky < 0 || i < iWSky;
        if (traceShadow(ro, rd, rt).hit) fxHits |= 1u << uint(i);
    }
    gSolidLeaves = false;

    // the surface the camera ray hit: where, which way it faces, what it's made of (and so whether it mirrors)
    vec3 p = camO + d * h.t;
    vec3 gn = !h.plant && dot(h.n, d) > 0.0 ? -h.n : h.n; // cross plants keep their upward normal across the horizon
    vec3 n = gn;                    // the normal light sees (bumped by a LabPBR normal map); gn goes to the denoiser
    vec4 m = material(h.id);
    vec3 pbrGlow = vec3(0.0);
    float wet = 0.0, puddle = 0.0, refScale = 1.0;
    if (h.hit) {
        if (uPbr != 0 && h.tile < 256u) {
            vec3 T, B;
            vec4 nm = pbrTexel(uAtlasN, h.tile, h.uv);
            if (faceFrame(gn, T, B)) {
                // LabPBR normals: red = right, green = down the texture (DirectX style), z rebuilt
                vec2 xy = nm.rg * 2.0 - 1.0;
                vec3 bn = normalize(T * xy.x + B * xy.y + gn * sqrt(max(0.0, 1.0 - dot(xy, xy))));
                if (dot(bn, -d) > 0.0) n = bn;
            }
            vec4 sp = pbrTexel(uAtlasS, h.tile, h.uv);
            float g = sp.g * 255.0;
            // red: perceptual smoothness; green: F0 (0..229), 230+ = metal; alpha: glow (255 = none)
            if (sp.r > 0.0 || g > 0.5) m = vec4(pow(1.0 - sp.r, 2.0), g >= 229.5 ? 1.0 : sp.g, g >= 229.5 ? 1.0 : 0.0, 1.0);
            if (sp.a < 0.999) pbrGlow = h.albedo * sp.a * 3.0;
        } else if (fxOn(FX_CINEMATIC) && h.ent == 0u && !h.plant && h.id != 18u && h.id != 161u && h.id != 20u && h.id != 79u && h.t < 22.0) {
            // Subtle close-range procedural surface micro-relief (fades out cleanly before distant aliasing can occur)
            vec3 T, B;
            if (faceFrame(gn, T, B)) {
                float relief = (1.0 - smoothstep(6.0, 22.0, h.t)) * 0.14;
                vec3 wp = p + vec3(uCamBlock);
                vec2 uvW = vec2(dot(wp, T), dot(wp, B)) * 4.5;
                float n0 = valueNoise(uvW);
                float nx = valueNoise(uvW + vec2(0.35, 0.0)) - n0;
                float ny = valueNoise(uvW + vec2(0.0, 0.35)) - n0;
                vec3 bn = normalize(gn + (T * nx + B * ny) * relief);
                if (dot(bn, -d) > 0.0) n = bn;
            }
        }
        // Effects: wet surfaces. While it rains here, whatever is open to the sky darkens and turns glossy, and
        // flat ground gathers puddles (smooth noise over the world) that reflect like still water.
        if (iWet >= 0) {
            if ((fxHits & (1u << uint(iWet))) == 0u) {
                wet = uWet * (gn.y > 0.7 ? 1.0 : 0.45);
                if (gn.y > 0.9 && !h.plant) {
                    vec2 wxz = p.xz + vec2(uCamBlock.xz);
                    float nz = valueNoise(wxz * 0.15) * 0.7 + valueNoise(wxz * 0.6) * 0.3;
                    puddle = smoothstep(0.58, 0.70, nz) * smoothstep(0.35, 0.9, uWet);
                }
            }
        }
        // the wet sheen and puddles reflect like water (Reflect: Water or All); a shiny block keeps its own
        float wetR = max(wet * 0.6, puddle);
        if (!h.plant && !(m.x < 0.9 && float(uReflections) >= m.w) && wetR > 0.0 && uReflections >= 1) {
            m = vec4(mix(0.3, 0.0, puddle), 0.02, 0.0, 1.0);
            refScale = wetR;
            if (puddle > 0.5) n = gn; // puddles are flat
        }
    }

    // M9 reflections, up to three mirror rays: the surface's own (Reflections setting: 1 = water and glass, 2 = also
    // metals, diamond, obsidian; a LabPBR pack's surfaces count as 1), the water or ice surface's, and clear glass's.
    // All three go through one call of reflectedLight below: each call site inlines its rays, and three of them made
    // the OpenGL shader too big for NVIDIA's compiler.
    int nRef = 0, rS = -1, rW = -1, rG = -1;
    vec3 sR = vec3(0.0), wp = vec3(0.0), wn = vec3(0.0, 1.0, 0.0), wR = vec3(0.0, 1.0, 0.0), gp = vec3(0.0), gnm = vec3(0.0, 1.0, 0.0);
    if (h.hit && !h.plant && m.x < 0.9 && float(uReflections) >= m.w) { sR = glossy(reflect(d, n), n, m.x); rS = nRef++; }
    if (h.water && uReflections >= 1 && d.y < -0.01) {
        wn = wsn.y > 0.2 ? wsn : vec3(0.0, 1.0, 0.0);
        wp = camO + d * h.waterT + wn * 0.01;
        wR = reflect(d, wn);
        if (wR.y < 0.02) { wn = vec3(0.0, 1.0, 0.0); wR = reflect(d, wn); }
        if (fxOn(FX_WAVES)) { // Effects: water waves tilt the surface; distance/angle-faded so far lakes never Moire stripe
            vec3 ww = waveNormal(wp.xz + vec2(uCamBlock.xz), h.waterT, max(-d.y, 0.0));
            vec3 r2 = reflect(d, ww);
            if (r2.y > 0.02) { wn = ww; wR = r2; }
        }
        rW = nRef++;
    }
    if (h.glass && uReflections >= 1 && (!h.hit || h.glassT < h.t)) {
        gnm = dot(h.glassN, d) > 0.0 ? -h.glassN : h.glassN;
        gp = camO + d * h.glassT + gnm * 1e-3;
        rG = nRef++;
    }
    vec3 RS = vec3(0.0), RW = vec3(0.0), RG = vec3(0.0);
    for (int i = 0; i < nRef; i++) {
        vec3 R = reflectedLight(i == rS ? p + gn * 1e-3 : i == rW ? wp : gp, i == rS ? sR : i == rW ? wR : reflect(d, gnm));
        if (i == rS) RS = R; else if (i == rW) RW = R; else RG = R;
    }

    vec3 light = vec3(0.0), albedo = vec3(0.0), extra = vec3(0.0);
    vec4 geom = vec4(0.0, 0.0, 0.0, 0.0);
    vec4 skyFog = vec4(0.0);
    if (!h.hit) {
        extra = skyView(d) * h.transmit; // kept here too so auto exposure still sees the sky
        skyFog = vec4(extra, 1.0);
    } else {
        vec3 emit = emission(h.id) * h.albedo * 1.5 * h.glow; // glow follows the texture: a torch's flame shines, its stick doesn't
        // lava as seen: its own texture colours at about 90% after exposure (uLavaGlow = 0.9 / last frame's
        // exposure). Any brighter and the red channel overflows, the tone mapper blends it toward white, and
        // it turns pink, worst at night when the exposure opens up. The light it casts is unchanged.
        if (h.id == 10u || h.id == 11u) emit = h.albedo * uLavaGlow;
        // every other light block seen directly the same way: its own texture at about 90% after exposure, not lit
        // on top (glowstone, jack o'lanterns and sea lanterns went past white and came out pale or pink)
        float glowAmt = 0.0;
        if (h.id != 10u && h.id != 11u) {
            vec3 e0 = emission(h.id) * 1.5 * h.glow;
            float k = max(e0.r, max(e0.g, e0.b));
            if (k > 0.0) {
                glowAmt = clamp(k / 1.5, 0.0, 1.0);
                // For dynamic/modded emissive blocks (Lanterns, Soul Lanterns, Allthemodium/Unobtainium ores, machines),
                // weight direct self-emission by texel brightness so dark iron frames & host stone stay crisp while
                // bright ore veins and lantern glass cores glow richly without washing out to flat white!
                if (h.id >= 200u) {
                    float pxBright = max(h.albedo.r, max(h.albedo.g, h.albedo.b));
                    float mask = smoothstep(0.14, 0.62, pxBright);
                    glowAmt *= mask;
                }
                emit = h.albedo * uLavaGlow * glowAmt;
            }
        }
        // a working machine's own faces glow (ModLights: a light in the light list on this block's cell)
        if (h.ent == 0u && h.id >= 97u && uLightCount > 0) {
            ivec3 hc = ivec3(floor(p - gn * 1e-3));
            for (int k = 0; k < min(uLightCount, 32); k++) {
                if (lights[k].w < 4095.5 || ivec3(floor(lights[k].xyz + 0.5)) != hc) continue;
                vec3 e1 = emission(uint(lights[k].w));
                glowAmt = max(glowAmt, clamp(max(e1.r, max(e1.g, e1.b)) / 8.0, 0.15, 0.5));
                emit = max(emit, h.albedo * uLavaGlow * glowAmt);
                break;
            }
        }
        vec3 directSun = (uDebugMask & 1) == 0 ? sunAndMoon(p, n, 256.0, h.plant) : vec3(0.0);
        if (fxOn(FX_CINEMATIC) && h.water && uSunDir.y > 0.05) {
            // Animated underwater sunlight caustics on submerged sand/stone beds
            vec3 wp = p + vec3(uCamBlock);
            float depth = max(h.t - h.waterT, 0.0);
            float caust = waterCaustics(wp.xz - uSunDir.xz * (depth * 0.35 / max(uSunDir.y, 0.25)));
            directSun *= 0.72 + 0.95 * caust * exp(-depth * 0.10);
        }
        vec3 direct = directSun + ((uDebugMask & 2) == 0 ? blockLights(p, n, h.plant) : vec3(0.0));

        vec3 indirect = bounceLight(p, n, h.plant);

        // Foliage subsurface translucency (sunlit backlit leaves & grass glow warm green)
        if (fxOn(FX_CINEMATIC) && (h.plant || h.id == 18u || h.id == 161u) && uSunDir.y > 0.02) {
            float skyOpen = smoothstep(0.02, 0.32, dot(indirect, vec3(0.3, 0.6, 0.1)));
            float back = pow(max(dot(d, uSunDir), 0.0), 3.0) * 0.42 + max(0.0, -dot(n, uSunDir)) * 0.14;
            direct += sunLight() * vec3(0.88, 1.08, 0.48) * back * skyOpen * (1.0 - uCloudShadow * cloudCover(p, uSunDir));
        }

        // Beta-faithful floor: a little light everywhere so caves and nights stay playable
        vec3 ambient = vec3(uAmbient);
        light = direct + indirect + ambient;
        // Subtle direct sun specular sheen added into denoised light (never un-denoised extra, preventing shadow-edge jitter)
        if (fxOn(FX_CINEMATIC) && !h.plant && h.id != 18u && h.id != 161u && h.id != 10u && h.id != 11u && dot(directSun, vec3(1.0)) > 0.02) {
            vec3 hv = normalize(uSunDir - d);
            float shin = mix(22.0, 64.0, max(wet, 1.0 - m.x));
            float spec = pow(max(dot(n, hv), 0.0), shin) * mix(0.05, 0.24, max(wet, clamp(1.0 - m.x, 0.0, 1.0)));
            light += directSun * spec / max(h.albedo, vec3(0.22));
        }
        // Rare, extremely bright samples ("fireflies", e.g. a bounce ray that happens to hit
        // lava) would take the denoiser many frames to average away. Cap them.
        float lum = dot(light, vec3(0.2126, 0.7152, 0.0722));
        if (lum > 12.0) light *= 12.0 / lum;
        // lava shows only its own glow: sunlight on top of it pushed it past white at midday
        if (h.id == 10u || h.id == 11u) light = vec3(0.0);
        light *= 1.0 - glowAmt;
        albedo = h.albedo * h.transmit * (1.0 - 0.45 * wet); // wet things are darker
        if (fxOn(FX_CINEMATIC) && max(emit.r, max(emit.g, emit.b)) > 0.01) {
            // Boost HDR emissives so torches, fire, lava, and lanterns bloom cleanly without blowing out modded ores
            vec3 warmTint = (h.id == 50u || h.id == 51u || h.id == 91u || h.id == 62u) ? vec3(1.15, 0.88, 0.56) : vec3(1.0);
            float hdrBoost = (h.id >= 200u) ? 1.38 : 2.20;
            emit *= warmTint * hdrBoost;
        }
        extra = (emit + pbrGlow) * h.transmit;

        // Effects: snow sparkle: a glinting texel that sees the sun, drawn sharp on top
        if (iSpark >= 0 && (fxHits & (1u << uint(iSpark))) == 0u) extra += sunLight() * sparkle * 8.0 * h.transmit;

        // the surface's own reflection (traced above)
        if (rS >= 0) {
            vec3 R = RS;
            if (m.z > 0.5) {
                // metal: mostly mirror, tinted by its own colour (albedo), so it stays in the denoised light
                light = mix(light, R, 0.8);
            } else {
                float F = fresnel(m.y, dot(-d, n)) * refScale;
                if (m.x > 0.15) {
                    // a blurry reflection is grainy: send it through the denoiser with the rest of the light
                    light = light * (1.0 - F) + F * R / max(h.albedo, vec3(0.05));
                    float l2 = dot(light, vec3(0.2126, 0.7152, 0.0722));
                    if (l2 > 12.0) light *= 12.0 / l2;
                } else {
                    light *= 1.0 - F;
                    extra += F * R * h.transmit;
                }
            }
        }
        geom = vec4(octEncode(gn), h.t, h.plant ? 0.75 : (1.0 + float(h.ent))); // w: 0 sky, 0.75 cross-plant, 1 world, 2+ mob

        // Air fog and aerial mist ONLY accumulate along the air segment (h.waterT when looking into water, never the
        // underwater ray length to the seafloor, which already has physical Beer-Lambert WATER_ABSORB!).
        float airDist = h.water ? h.waterT : h.t;
        float fog = clamp((airDist - uFogStart) / max(uFogEnd - uFogStart, 1.0), 0.0, 1.0);
        if (fxOn(FX_CINEMATIC_SKY)) {
            float fogMix = fog;
            if (fxOn(FX_HAZE)) {
                // Gentle distant aerial perspective starting past 48 blocks so close cliffs & trees stay crisp
                float wy = p.y + float(uCamBlock.y);
                float valley = exp(-max(wy - 62.0, 0.0) / 36.0);
                float mistDist = max(airDist - 48.0, 0.0);
                float mistDensity = (0.0014 + 0.0016 * valley) * (1.0 + 1.80 * uRain);
                float mist = 1.0 - exp(-mistDist * mistDensity);
                fogMix = max(fog, mist * mix(0.36, 0.78, uRain));
            }
            vec3 fogCol = cinematicSkyBase(normalize(vec3(d.x, max(d.y, 0.0), d.z)));
            float sunH = clamp(uSunDir.y, -0.2, 1.0);
            vec3 sunMie = mix(vec3(1.0, 0.48, 0.18), vec3(1.0, 0.94, 0.82), smoothstep(0.0, 0.30, sunH));
            fogCol += sunMie * pow(max(dot(d, uSunDir), 0.0), 6.0) * 0.18 * smoothstep(-0.08, 0.12, sunH) * (1.0 - 0.8 * uRain);
            skyFog = vec4(fogCol, clamp(fogMix, 0.0, 1.0));
        } else {
            skyFog = vec4(skyRadiance(d), fog);
        }
    }

    // water surface: its own colour lit by sky and sun, laid over what's beneath
    if (h.water) {
        float a = h.waterAlpha;
        // lit by the face it was seen through, with smooth shading on sloped water tops and face shading on vertical walls
        vec3 sn = wsn;
        float faceShade = sn.y > 0.2 ? 0.78 + 0.22 * sn.y : sn.y < -0.5 ? 0.5 : abs(sn.z) > 0.5 ? 0.8 : 0.6;
        // sky light only where the sky is open above it (water in a cave used to glow with it), the sun only where
        // it reaches, and the nearest bright light block (its ray from the batch above)
        float open = iWSky < 0 ? 3.0 : 3.0 - float(bitCount((fxHits >> uint(iWSky)) & 7u));
        float skyVis = open < 0.5 ? 0.03 : mix(0.15, 1.0, open * open / 9.0);
        vec3 sunW = iWSun >= 0 && (fxHits & (1u << uint(iWSun))) == 0u ? sunLight() * dot(sn, uSunDir) : vec3(0.0);
        vec3 torch = iWTorch >= 0 && (fxHits & (1u << uint(iWTorch))) == 0u ? wTorch : vec3(0.0);
        vec3 wCol = fxOn(FX_CINEMATIC) ? mix(h.waterColor, vec3(0.03, 0.12, 0.22), 0.55) : h.waterColor;
        vec3 surf = wCol * (skyRadiance(vec3(0, 1, 0)) * (0.25 + 0.75 * uDaylight) * faceShade * skyVis
                                    + sunW + torch) * (fxOn(FX_CINEMATIC) ? 0.36 : 0.26);
        // (Beta's water texture is nearly pure blue; any brighter and the blue channel
        //  overflows, the tone mapper blends it toward white, and it turns lilac.)
        albedo *= 1.0 - a;
        extra = mix(extra, surf, a);
        if (!h.hit) skyFog.rgb = mix(skyFog.rgb, surf, a);
        // M9: the water (or ice) surface reflects, a lot at a glancing angle, little straight down (traced above)
        if (rW >= 0) {
            // the light on the water sets how well it mirrors: bright (open sky, sun, a torch beside it) it is a clear
            // mirror, in a dark cave it is a dull black pool; rain-pocked water scatters grazing sky glare so oceans
            // stay rich blue-teal instead of turning milky white against Distant Horizons LOD water!
            float wLit = clamp(max(skyVis * (0.25 + 0.75 * uDaylight), dot(sunW, vec3(0.3, 0.6, 0.1)) + 2.0 * dot(torch, vec3(0.3, 0.6, 0.1))), 0.0, 1.0);
            float f0 = fxOn(FX_CINEMATIC) ? 0.03 : 0.02;
            float rainDamp = mix(1.0, 0.48, uRain);
            float F = min(fresnel(f0, dot(-d, wn)) * mix(0.3, 1.0, sqrt(wLit)) * rainDamp, mix(0.56, 0.38, uRain));
            vec3 R = RW;
            if (fxOn(FX_CINEMATIC) && dot(sunW, vec3(1.0)) > 0.02) {
                vec3 hv = normalize(uSunDir - d);
                R += sunLight() * pow(max(dot(wn, hv), 0.0), 90.0) * 1.6;
            }
            albedo *= 1.0 - F;
            extra = extra * (1.0 - F) + F * R;
            if (!h.hit) skyFog.rgb = skyFog.rgb * (1.0 - F) + F * R;
        }
    }
    // M9: the clear part of glass reflects a little too (4% straight on, much more at a glancing angle; traced above)
    if (rG >= 0) {
        float F = fresnel(0.04, dot(-d, gnm));
        vec3 R = RG;
        albedo *= 1.0 - F;
        extra = extra * (1.0 - F) + F * R;
        if (!h.hit) skyFog.rgb = skyFog.rgb * (1.0 - F) + F * R;
    }

    // Effects: god rays, up to 40 blocks out (in the light for surfaces, so the denoiser smooths them; on the sky
    // directly, scaled to the sky's display brightness)
    if (iGod >= 0) {
        float vis = 0.0;
        for (int i = 0; i < godN; i++) if ((fxHits & (1u << uint(iGod + i))) == 0u) vis += 1.0 - uCloudShadow * cloudCover(camO + d * (godEnd * (float(i) + jit) / float(godN)), uSunDir);
        vec3 rays = godRays(d, godEnd, vis / float(godN));
        // Haze in front of the surface. Dividing by a dark surface colour (0.05) blew the noisy shafts up 20x; the
        // denoiser clamped them and the long rays near the horizon came out as a dark band. 0.35 caps that at 3x.
        if (h.hit) light += rays / max(albedo, vec3(0.35));
        else skyFog.rgb += rays * 0.35;
    }

    imageStore(outLight, px, vec4(max(light, vec3(0.0)), 1.0));
    // DLSS Ray Reconstruction's guides (rr_guides.comp) ride in the spare alphas: the roughness of what the camera sees
    // (1 = matte) and its reflectance (F0; -1 = a metal, whose colour is its reflectance). Only where a mirror ray was
    // traced: a surface the tracer doesn't reflect on is matte to it too.
    float gRough = 1.0, gF0 = 0.0;
    if (rS >= 0) { gRough = m.x; gF0 = m.z > 0.5 ? -1.0 : m.y; }
    if (rG >= 0) { gRough = 0.0; gF0 = 0.04; } // clear glass in front
    if (rW >= 0) { gRough = 0.0; gF0 = 0.02; } // a water or ice surface in front
    imageStore(outAlbedo, px, vec4(albedo, gRough));
    imageStore(outExtra, px, vec4(max(extra, vec3(0.0)), gF0));
    storeGeom(px, geom);
    // Write the solid underwater surface (h.t) rather than the water surface (h.waterT) so OpenGL-rendered
    // players, mobs, held items and particles submerged in water pass the depth test while walls/seafloor still occlude them.
    imageStore(outDepth, px, vec4(h.hit ? h.t : (h.water ? h.waterT : -1.0)));
    imageStore(outSkyFog, px, max(skyFog, vec4(0.0)));
}
