#include <libpolicyts/libpolicyts.h>

#include <absl/flags/flag.h>
#include <absl/flags/parse.h>
#include <absl/strings/str_cat.h>
#include <spdlog/spdlog.h>

#include <ranges>
#include <string>
#include <vector>

constexpr double INF_D = std::numeric_limits<double>::max();
constexpr int INF_I = std::numeric_limits<int>::max();

enum class ClusterLevel {
    Min,
    Half,
    Max,
};

auto AbslParseFlag(absl::string_view text, ClusterLevel *cluster_level, std::string *error) -> bool
{
    if (text == "min") {
        *cluster_level = ClusterLevel::Min;
        return true;
    }
    if (text == "half") {
        *cluster_level = ClusterLevel::Half;
        return true;
    }
    if (text == "max") {
        *cluster_level = ClusterLevel::Max;
        return true;
    }
    *error = "unknown value for enumeration";
    return false;
}
auto AbslUnparseFlag(ClusterLevel cluster_level) -> std::string
{
    switch (cluster_level) {
    case ClusterLevel::Min:
        return "min";
    case ClusterLevel::Half:
        return "half";
    case ClusterLevel::Max:
        return "max";
    }
    return absl::StrCat(cluster_level);
}

// NOLINTBEGIN
ABSL_FLAG(bool, debug, false, "Set to true to enable debug logging");
ABSL_FLAG(std::string, environment, "", "String name of the environment");
ABSL_FLAG(std::string, problems_path, "", "Path to problems file");
ABSL_FLAG(std::string, output_dir, "/opt/pts/", "Base path to store all checkpoints and metrics");
ABSL_FLAG(std::string, export_suffix, "", "Export suffix to place on output logs/files");
ABSL_FLAG(int, search_budget, INF_I, "Maximum number of expanded nodes before termination");
ABSL_FLAG(ClusterLevel, cluster_level, ClusterLevel::Half, "Level in the Louvain clustering to sample from");
ABSL_FLAG(int, num_threads, 1, "Number of threads to run in the search thread pool");
// NOLINTEND

namespace {

template <typename T>
struct Node {
    T state;
    int id;

    Node() = delete;
    Node(T state_, int _id = 0)
        : state(std::move(state_)), id(_id)
    {}

    // Apply action, set parent and costs
    void apply_action(int a)
    {
        state.apply_action(a);
    }

    struct Hasher {
        using is_transparent = void;
        std::size_t operator()(const Node &node) const
        {
            return node.state.get_hash();
        }
        auto operator()(const Node *node) const -> std::size_t
        {
            assert(node);
            return node->state.get_hash();
        }
    };
    struct CompareEqual {
        using is_transparent = void;
        bool operator()(const Node &lhs, const Node &rhs) const
        {
            return lhs.state == rhs.state;
        }
        auto operator()(const Node *lhs, const Node *rhs) const -> bool
        {
            assert(lhs);
            assert(rhs);
            return lhs->state == rhs->state;
        }
    };
};

struct ClusterStats {
    int num_colors;
    int total_edges;
    int counter_edge_color_diff;
};

template <typename T>
struct SearchInput {
    int problem_num;
    T root_state;
    ClusterLevel cluster_level;
    int budget;
};

auto get_cluster_level(ClusterLevel cluster_level, const libpts::clustering::ClusterGraphs &graph_wrapper) -> int
{
    switch (cluster_level) {
    case ClusterLevel::Min:
        return 0;
    case ClusterLevel::Half:
        return static_cast<int>(graph_wrapper.hierarchy_size() / 2);
    case ClusterLevel::Max:
        return graph_wrapper.hierarchy_size() - 1;
    }
    std::unreachable();
}

template <typename T>
auto find_cluser_stats(const SearchInput<T> search_input) -> ClusterStats
{
    using NodeT = Node<T>;
    using NodeSet = absl::flat_hash_set<NodeT *, typename NodeT::Hasher, typename NodeT::CompareEqual>;
    libpts::StablePool<NodeT> node_pool;
    NodeSet generated;

    // Init
    int budget = search_input.budget;
    int node_id_counter = -1;
    std::deque<NodeT *> open;
    std::vector<std::pair<int, int>> id_edges;

    // Root
    const auto root_node_ptr = node_pool.emplace(search_input.root_state, ++node_id_counter);
    generated.insert(root_node_ptr);
    open.push_back(root_node_ptr);

    while (!open.empty() && --budget > 0) {
        NodeT *current = open.front();
        open.pop_front();

        for (int a : std::views::iota(0) | std::views::take(current->state.num_actions)) {
            NodeT child = *current;
            child.apply_action(a);

            // Self loop
            if (child.state == current->state) {
                continue;
            }

            // State is not solution but has separate terminal condition, we don't generate
            if (!child.state.is_solution() && child.state.is_terminal()) {
                continue;
            }

            // Previously generated
            if (generated.contains(&child)) {
                auto prev_generated = generated.find(&child);
                id_edges.emplace_back(current->id, (*prev_generated)->id);
                continue;
            }

            child.id = ++node_id_counter;
            id_edges.emplace_back(current->id, child.id);
            auto child_node_ptr = node_pool.emplace(std::move(child));
            generated.insert(child_node_ptr);
            open.push_back(child_node_ptr);
        }
    }

    // Create graph
    int NUM_VERTICES = node_id_counter + 1;
    std::vector<int> edges;
    edges.reserve(id_edges.size() * 2);
    for (const auto &[id_from, id_to] : id_edges) {
        edges.push_back(id_from);
        edges.push_back(id_to);
    }
    libpts::clustering::ClusterGraphs G{NUM_VERTICES, edges, 0};
    int cluster_level = get_cluster_level(search_input.cluster_level, G);

    // Statistics for nodes in neighbouring clusters
    int counter_edge_color_diff = 0;
    for (const auto &[ei, ej] : id_edges) {
        auto ci = G.get_cluster_id(ei, cluster_level);
        auto cj = G.get_cluster_id(ej, cluster_level);
        counter_edge_color_diff += ci == cj ? 0 : 1;
    }
    const auto num_colors = G.num_clusters(cluster_level);
    spdlog::debug(
        std::format(
            "Problem {:>6d}, num_colors={:>6d} total_edges = {:>12d}, counter_edge_color_diff = {:d}",
            search_input.problem_num,
            num_colors,
            id_edges.size(),
            counter_edge_color_diff
        )
    );
    return {
        .num_colors = num_colors,
        .total_edges = static_cast<int>(id_edges.size()),
        .counter_edge_color_diff = counter_edge_color_diff
    };
}

template <typename EnvT>
void runner()
{
    // Load problems
    auto [problems, _] = libpts::env::load_problems<EnvT>(absl::GetFlag(FLAGS_problems_path));
    if (problems.empty()) {
        SPDLOG_ERROR("No problems were loaded.");
        std::exit(1);
    }

    // Search inputs
    auto to_problem = [](auto &&p) -> SearchInput<EnvT> {
        return {
            .problem_num = static_cast<int>(std::get<0>(p)),
            .root_state = std::get<1>(p),
            .cluster_level = absl::GetFlag(FLAGS_cluster_level),
            .budget = absl::GetFlag(FLAGS_search_budget),
        };
    };
    std::vector<SearchInput<EnvT>> inputs =
        problems | std::views::enumerate | std::views::transform(to_problem) | std::ranges::to<std::vector>();

    // Install signaller
    std::shared_ptr<libpts::StopToken> stop_token = libpts::signal_installer();

    spdlog::set_level(spdlog::level::info);
    if (absl::GetFlag(FLAGS_debug)) {
        spdlog::set_level(spdlog::level::debug);
    }

    libpts::ThreadPool<SearchInput<EnvT>, ClusterStats> pool(absl::GetFlag(FLAGS_num_threads));
    std::vector<ClusterStats> results = pool.run(find_cluser_stats<EnvT>, inputs);

    double metric = 0;
    for (const auto &result : results) {
        metric += static_cast<double>(result.counter_edge_color_diff) / result.num_colors;
    }
    metric /= static_cast<double>(results.size());
    spdlog::info(std::format("Average shared edges per color: {:.4f}", metric));
}

}    // namespace

int main(int argc, char **argv)
{
    absl::ParseCommandLine(argc, argv);

    // Create output directory if it doesn't exist
    std::filesystem::create_directories(absl::GetFlag(FLAGS_output_dir));

    // Initialize torch and loggers (console + file)
    std::string export_suffix = absl::GetFlag(FLAGS_export_suffix);
    if (export_suffix != "") {
        export_suffix = absl::StrCat("_", export_suffix);
    }
    libpts::init_loggers(false, absl::GetFlag(FLAGS_output_dir), absl::StrCat("_cluster_analyis", export_suffix));

    // Dump invocation of program
    libpts::log_flags(argc, argv);

    if (absl::GetFlag(FLAGS_environment) == libpts::env::BoulderDashState::name) {
        runner<libpts::env::BoulderDashState>();
    } else if (absl::GetFlag(FLAGS_environment) == libpts::env::CraftWorldState::name) {
        runner<libpts::env::CraftWorldState>();
    } else if (absl::GetFlag(FLAGS_environment) == libpts::env::SokobanState::name) {
        runner<libpts::env::SokobanState>();
    } else if (absl::GetFlag(FLAGS_environment) == libpts::env::TSPDeadlockState::name) {
        runner<libpts::env::TSPDeadlockState>();
    } else {
        SPDLOG_ERROR("Unknown environment type: {:s}.", absl::GetFlag(FLAGS_environment));
        std::exit(1);
    }

    libpts::close_loggers();
}
