"""Optional WebGPU MLP with round-trip transfers included by the caller's timer."""
import numpy as np

from .scenes import ROOT


class WebGPU:
    def __init__(self, weights):
        import wgpu

        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        self.info = dict(adapter.info)
        self.device = adapter.request_device_sync()
        self.usage = wgpu.BufferUsage
        self.weights = self.device.create_buffer_with_data(data=weights, usage=self.usage.STORAGE)
        module = self.device.create_shader_module(code=(ROOT / "runtime/inference.wgsl").read_text())
        self.pipeline = self.device.create_compute_pipeline(layout="auto", compute=dict(module=module, entry_point="main"))
        self.buffers = {}

    def prepare(self, count):
        if count in self.buffers:
            return
        device, usage = self.device, self.usage
        incoming = device.create_buffer(size=count * 24, usage=usage.STORAGE | usage.COPY_DST)
        outgoing = device.create_buffer(size=count * 4, usage=usage.STORAGE | usage.COPY_SRC)
        group = device.create_bind_group(layout=self.pipeline.get_bind_group_layout(0), entries=[
            dict(binding=index, resource=dict(buffer=buffer, offset=0, size=buffer.size))
            for index, buffer in enumerate((incoming, self.weights, outgoing))])
        self.buffers[count] = (incoming, outgoing, group)
        if len(self.buffers) > 6:
            earliest = next(iter(self.buffers))
            a, b, _ = self.buffers.pop(earliest)
            a.destroy()
            b.destroy()

    def predict(self, x, out):
        self.prepare(len(x))
        incoming, outgoing, group = self.buffers[len(x)]
        queue = self.device.queue
        queue.write_buffer(incoming, 0, x)
        encoder = self.device.create_command_encoder()
        compute = encoder.begin_compute_pass()
        compute.set_pipeline(self.pipeline)
        compute.set_bind_group(0, group)
        compute.dispatch_workgroups((len(x) + 63) // 64)
        compute.end()
        queue.submit([encoder.finish()])
        out[:] = np.frombuffer(queue.read_buffer(outgoing), dtype=np.float32)
