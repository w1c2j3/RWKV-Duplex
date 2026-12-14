// One model, independent Lightning states. No audio or turn policy in this module.
#include <pybind11/pybind11.h>
#include "rwkv/runtime/rwkv_server_backend.hpp"

namespace py = pybind11;
using rwkv7_server::ModelBackend;

static void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

struct State {
    std::shared_ptr<ModelBackend> owner;
    rwkv7_server::GenerationState data;
    rwkv7_server::DeviceLogits logits;
};

class Model {
    std::shared_ptr<ModelBackend> backend;
    int device;
    py::object torch;

    void validate(const State& state) const {
        if (state.owner != backend) throw py::value_error("State belongs to another model");
        int current;
        check(cudaGetDevice(&current));
        if (current != device) throw py::value_error("Set the model's GPU as current device");
    }

    py::object empty(int n, const char* dtype) const {
        return torch.attr("empty")(n, py::arg("dtype") = torch.attr(dtype),
                                  py::arg("device") = "cuda:" + std::to_string(device));
    }

    static void* ptr(const py::object& x) {
        return reinterpret_cast<void*>(x.attr("data_ptr")().cast<uintptr_t>());
    }

    cudaStream_t stream() const {
        auto s = torch.attr("cuda").attr("current_stream")(device);
        return reinterpret_cast<cudaStream_t>(s.attr("cuda_stream").cast<uintptr_t>());
    }

public:
    Model(const std::string& path, bool wkv32) : torch(py::module_::import("torch")) {
        check(cudaGetDevice(&device));
        backend = std::make_shared<ModelBackend>(path, wkv32, false, "off");
    }
    int width() const { return backend->hidden_size(); }
    int vocab() const { return backend->vocab_size(); }

    State create() const {
        int current;
        check(cudaGetDevice(&current));
        if (current != device) throw py::value_error("Wrong GPU");
        State s{backend, backend->create_state(1), {}};
        check(cudaStreamSynchronize(nullptr));
        return s;
    }
    State clone(const State& src) const {
        validate(src);
        auto dst = create();
        backend->copy_state_slice(src.data, 0, dst.data, 0, 1);
        check(cudaStreamSynchronize(nullptr));
        return dst;
    }
    py::object embedding(int token) const {
        if (token < 0 || token >= vocab()) throw py::index_error("Invalid token");
        int current;
        check(cudaGetDevice(&current));
        if (current != device) throw py::value_error("Wrong GPU");
        auto out = empty(width(), "float16");
        const auto* table = backend->raw_embedding_table_gpu();
        if (!table) throw std::runtime_error("Missing raw embeddings");
        check(cudaMemcpyAsync(ptr(out), table + size_t(token) * width(), width() * sizeof(half),
                              cudaMemcpyDeviceToDevice, stream()));
        return out;
    }
    py::tuple step(State& state, py::object x) const {
        validate(state);
        if (!py::isinstance(x, torch.attr("Tensor")) || !x.attr("is_cuda").cast<bool>() ||
            x.attr("get_device")().cast<int>() != device || !x.attr("dtype").is(torch.attr("float16")) ||
            !x.attr("is_contiguous")().cast<bool>() || x.attr("numel")().cast<int>() != width())
            throw py::value_error("Expected one contiguous FP16 embedding on the model GPU");
        auto hidden = empty(width(), "float16");
        auto scores = empty(vocab(), "float32");
        auto s = stream();
        auto* in = static_cast<half*>(ptr(x));
        auto* out = static_cast<half*>(ptr(hidden));
        void* logits = ptr(scores);
        backend->forward_embeds(in, 1, 1, true, state.data, state.logits, out, s);
        check(cudaMemcpyAsync(logits, state.logits.values.p, vocab() * sizeof(float),
                              cudaMemcpyDeviceToDevice, s));
        check(cudaStreamSynchronize(s));
        return py::make_tuple(scores, hidden);
    }
};

PYBIND11_MODULE(_rwkv_inference, m) {
    py::class_<State>(m, "State");
    py::class_<Model>(m, "Model")
        .def(py::init<const std::string&, bool>(), py::arg("path"), py::arg("wkv32") = true)
        .def_property_readonly("width", &Model::width)
        .def_property_readonly("vocab", &Model::vocab)
        .def("create_state", &Model::create)
        .def("clone_state", &Model::clone)
        .def("embedding", &Model::embedding)
        .def("step", &Model::step);
}
