// Signed distance to a filled outline, capped at 12 layout units.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

#ifdef _WIN32
#define CONTOUR_API extern "C" __declspec(dllexport)
#else
#define CONTOUR_API extern "C"
#endif

namespace {
constexpr int cells = 16;
constexpr double cell_width = 16.0, clearance = 12.0;

int cell(double coordinate) {
    return static_cast<int>(std::clamp(std::floor(coordinate / cell_width),
                                       0.0, static_cast<double>(cells - 1)));
}

struct Edge {
    double x, y, end_y, dx, dy, length_squared;
};

class Index {
    std::vector<Edge> edges;
    std::array<std::vector<size_t>, cells * cells> nearby;
    std::array<std::vector<size_t>, cells> rays;

public:
    Index(size_t count, const double* starts, const double* ends,
          const double* vectors, const double* lengths) {
        edges.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            double x = starts[2*i], y = starts[2*i+1];
            double end_x = ends[2*i], end_y = ends[2*i+1];
            edges.push_back({x, y, end_y, vectors[2*i], vectors[2*i+1], lengths[i]});
            double low = std::min(y, end_y), high = std::max(y, end_y);
            int left = cell(std::min(x, end_x) - clearance);
            int right = cell(std::max(x, end_x) + clearance);
            for (int row = cell(low - clearance); row <= cell(high + clearance); ++row) {
                for (int col = left; col <= right; ++col)
                    nearby[row*cells + col].push_back(i);
            }
            // Winding uses the whole ray, including edges outside the distance window.
            if (y != end_y) {
                for (int row = cell(low); row <= cell(high); ++row)
                    rays[row].push_back(i);
            }
        }
    }

    double room(double x, double y) const {
        int row = cell(y);
        double best = clearance * clearance;
        for (size_t i : nearby[row*cells + cell(x)]) {
            const Edge& e = edges[i];
            double dx = x - e.x, dy = y - e.y;
            double t = std::clamp((dx*e.dx + dy*e.dy) / e.length_squared, 0.0, 1.0);
            dx -= t*e.dx;
            dy -= t*e.dy;
            best = std::min(best, dx*dx + dy*dy);
        }
        int winding = 0;
        for (size_t i : rays[row]) {
            const Edge& e = edges[i];
            if ((e.y > y) != (e.end_y > y) && e.x + (y-e.y)*e.dx/e.dy > x)
                winding += e.dy > 0 ? 1 : -1;
        }
        return winding ? std::sqrt(best) : -std::sqrt(best);
    }
};
}

CONTOUR_API Index* contour_v1_create(size_t count, const double* starts,
                                      const double* ends, const double* vectors,
                                      const double* lengths) noexcept {
    try {
        return new Index(count, starts, ends, vectors, lengths);
    } catch (...) {
        // Vector allocations may fail. Never propagate C++ exceptions through ctypes.
        return nullptr;
    }
}

CONTOUR_API void contour_v1_destroy(Index* index) noexcept { delete index; }

CONTOUR_API void contour_v1_room(const Index* index, size_t count,
                                 const double* points, double* result) noexcept {
    for (size_t i = 0; i < count; ++i)
        result[i] = index->room(points[2*i], points[2*i+1]);
}
