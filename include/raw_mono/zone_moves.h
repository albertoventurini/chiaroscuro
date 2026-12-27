#ifndef RAW_MONO_ZONE_MOVES_H
#define RAW_MONO_ZONE_MOVES_H

#include "raw_mono/zones.h"

#include <algorithm>
#include <cmath>

// The Zones tool: makes single zones of the finished photo lighter or darker,
// or several together through the four groups.
//
//   settings (ZoneParams)  ->  wanted move of each zone (ZoneMoves)
//                          ->  a smooth curve over all tones (ZoneMap)

namespace raw_mono {

// Tones keep at least this share of their distance, whatever a tone control
// asks for, so texture gets faint but never vanishes and tones never swap
// order.  Also the least distance of neighbouring zones, in zones.  Judgement
// call; the one value for the Zones tool and the four tone sliders.
inline constexpr float MIN_TONE_SPACING = 0.1f;

// The furthest that the tool moves a zone, in zones.
inline constexpr float MAX_ZONE_MOVE = 1.0f;

// A move is in zones: +1 makes a tone one zone lighter.  Group moves and
// fine-tuning are kept apart, so that moving or resetting a group leaves the
// fine-tuning alone.
struct ZoneParams {
    float groups[NUM_ZONE_GROUPS] = {};  // -1 to +1
    float fine[NUM_ZONES] = {};          // added to the zone's share of the groups

    bool is_zero() const
    {
        return std::all_of(groups, groups + NUM_ZONE_GROUPS, [](float v) { return v == 0.0f; })
            && std::all_of(fine, fine + NUM_ZONES, [](float v) { return v == 0.0f; });
    }
    friend bool operator==(const ZoneParams& a, const ZoneParams& b)
    {
        return std::equal(a.groups, a.groups + NUM_ZONE_GROUPS, b.groups)
            && std::equal(a.fine, a.fine + NUM_ZONES, b.fine);
    }
    friend bool operator!=(const ZoneParams& a, const ZoneParams& b) { return !(a == b); }
};

// What the groups alone do to a zone.
inline float zone_group_share(const ZoneParams& p, int zone)
{
    float w[NUM_ZONE_GROUPS], sum = 0.0f;
    zone_group_move_weights(static_cast<float>(zone), w);
    for (int g = 0; g < NUM_ZONE_GROUPS; ++g)
        sum += w[g] * p.groups[g];
    return sum;
}

// Moves wanted for the 11 zones, before tones are kept in order.
struct ZoneMoves {
    float v[NUM_ZONES] = {};
    float  operator[](int i) const { return v[i]; }
    float& operator[](int i)       { return v[i]; }
    bool is_zero() const
    {
        return std::all_of(v, v + NUM_ZONES, [](float m) { return m == 0.0f; });
    }
};

struct ZoneMoveRange { float lo, hi; };

// How far one setting of the tool may move a zone.  Nothing is darker than
// black or lighter than white, so zone 0 can only go up and zone X only down.
// `below` is what the photo's own setting does to the zone when this is the
// setting of a mask: a mask may take back a lifted black.
inline ZoneMoveRange zone_move_range(int zone, float below = 0.0f)
{
    return { zone == 0 ? std::min(0.0f, -below) : -MAX_ZONE_MOVE,
             zone == NUM_ZONES - 1 ? std::max(0.0f, -below) : MAX_ZONE_MOVE };
}

// The move that one setting asks of a zone.
inline float zone_move(const ZoneParams& p, int zone, float below = 0.0f)
{
    const ZoneMoveRange r = zone_move_range(zone, below);
    return std::clamp(zone_group_share(p, zone) + p.fine[zone], r.lo, r.hi);
}

// The moves of a setting, added to `below`.  Each setting has the full range
// for itself: a mask can go on where the photo's own setting ends.
inline ZoneMoves zone_moves(const ZoneParams& p, const ZoneMoves& below = {})
{
    ZoneMoves m;
    for (int n = 0; n < NUM_ZONES; ++n)
        m[n] = below[n] + zone_move(p, n, below[n]);
    return m;
}

// Where every tone ends up.  At the zones it is the closest placement to the
// wanted one that stays on the scale and keeps neighbours MIN_TONE_SPACING
// apart; in between it is smooth.
//
// Closest is meant by least squares.  With q[n] = position - spacing * n, the
// spacing rule says that q never falls, so this is an isotonic regression,
// solved exactly by pooling adjacent violators.  Zones that collide share the
// loss equally: no zone has priority.
class ZoneMap {
public:
    explicit ZoneMap(const ZoneMoves& moves)
    {
        constexpr int N = NUM_ZONES;
        constexpr double gap = MIN_TONE_SPACING;

        struct Block { double sum; int count; } blocks[N];
        int nb = 0;
        for (int n = 0; n < N; ++n) {
            blocks[nb++] = { n + double(moves[n]) - gap * n, 1 };
            while (nb > 1 && blocks[nb - 2].sum * blocks[nb - 1].count
                                 > blocks[nb - 1].sum * blocks[nb - 2].count) {
                blocks[nb - 2].sum   += blocks[nb - 1].sum;
                blocks[nb - 2].count += blocks[nb - 1].count;
                --nb;
            }
        }
        for (int b = 0, n = 0; b < nb; ++b)
            for (int i = 0; i < blocks[b].count; ++i, ++n)
                q_[n] = static_cast<float>(std::clamp(
                    blocks[b].sum / blocks[b].count, 0.0, (1.0 - gap) * (N - 1)));

        // Cubic Hermite between the zones.  The slopes are those of a
        // shape-preserving cubic through the *moves* (Fritsch and Butland
        // 1984: the harmonic mean of the neighbouring differences, 0 at a
        // peak or dip).  So a move never swings past zero: a single zone acts
        // from the zone below it to the zone above and nowhere else, unless
        // the limit below steps in.
        constexpr float level = 1.0f - MIN_TONE_SPACING;  // slope of q without moves
        float rise[N - 1];
        for (int n = 0; n < N - 1; ++n)
            rise[n] = q_[n + 1] - q_[n];
        slope_[0]     = rise[0];
        slope_[N - 1] = rise[N - 2];
        for (int n = 1; n < N - 1; ++n) {
            const float a = rise[n - 1] - level, b = rise[n] - level;
            slope_[n] = level + (a * b > 0.0f ? 2.0f * a * b / (a + b) : 0.0f);
        }
        // Then the limit that keeps q itself from falling (Fritsch and
        // Carlson 1980).  It acts where neighbours are pressed closer than
        // 0.4 zones: a smooth curve that has to be nearly flat on one side of
        // a zone cannot be steep right after it.  It costs the tones just
        // beyond less than 0.12 zones.
        for (int n = 0; n < N; ++n) {
            const float least = std::min(rise[std::max(n - 1, 0)],
                                         rise[std::min(n, N - 2)]);
            slope_[n] = std::clamp(slope_[n], 0.0f, 3.0f * std::max(least, 0.0f));
        }
    }

    // Finished zone of a zone.
    float at_zone(int n) const { return q_[n] + MIN_TONE_SPACING * n; }

    // Finished zone of any tone, given as a zone from 0 to 10.
    float operator()(float zone) const
    {
        zone = std::clamp(zone, 0.0f, static_cast<float>(NUM_ZONES - 1));
        const int n = std::min(static_cast<int>(zone), NUM_ZONES - 2);
        const float t = zone - n, s = 1.0f - t;
        const float q = s * s * ((1.0f + 2.0f * t) * q_[n]     + t * slope_[n])
                      + t * t * ((1.0f + 2.0f * s) * q_[n + 1] - s * slope_[n + 1]);
        return q + MIN_TONE_SPACING * zone;
    }

private:
    float q_[NUM_ZONES];      // position less the least it can be
    float slope_[NUM_ZONES];  // of q
};

} // namespace raw_mono

#endif // RAW_MONO_ZONE_MOVES_H
