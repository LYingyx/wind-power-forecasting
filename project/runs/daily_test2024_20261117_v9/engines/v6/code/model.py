"""R4 with an isolated teacher objective. Inference and other losses are unchanged."""
from parent_model import SharedModel as Parent, configure, seed_all
from representation import lerp
import torch
from torch.func import functional_call


class SharedModel(Parent):
    def forward(self, b, *, teacher_base=None, teacher_target=None):
        if teacher_target is not None:
            return self.with_parameters(b, teacher_base, teacher_target)
        return super().forward(b)

    def isolated_teacher_power(self, b, base, target):
        # Detach all shared weights, not just Decoder/Head. The target was
        # computed outside functional_call and retains its teacher-only graph.
        # Do not use no_grad here: d(power)/d(target) must remain available.
        state = {k: v.detach() for k, v in self.named_parameters()}
        state.update({k: v.detach() for k, v in self.named_buffers()})
        return functional_call(self, state, (b,),
            dict(teacher_base=base.detach(), teacher_target=target), strict=True)

    def loss_terms(self, b, y):
        mse_weight = self.spec.get('mse_weight', 0.)
        def point(p):
            return (p-y).abs().mean()+mse_weight*(p-y).square().mean()
        z, base = self.latent(b)
        origin = lerp(z, b['offset'], z.new_zeros(1))
        # This detach also prevents teacher gradients reaching weather encoding
        # indirectly through posterior inputs.
        target, kl = self.teacher(y-b['h'][:, -1:], (base-origin).detach(), b['offset'])
        teacher_power = self.isolated_teacher_power(b, base, target)
        context = self.window.features(z, b['offset'], b['state_c'])
        noise = torch.randn_like(target)
        t = torch.rand(len(y), device=y.device, dtype=y.dtype)
        detached = target.detach()
        mixed = (1-t[:, None, None])*noise+t[:, None, None]*detached
        matching = (self.flow(mixed, t, context)-(detached-noise)).square().mean()
        student_noise = torch.randn(len(y), 4, 7, 4, device=y.device, dtype=y.dtype)
        student_params = self.flow.sample(student_noise, context)
        student_power = self.sampled_power(b, base, student_params).mean(1)
        return dict(teacher=point(teacher_power), student=point(student_power),
                    matching=matching, kl=kl)

    def training_loss(self, b, y):
        if not self.generative:
            return super().training_loss(b, y)
        loss = self.loss_terms(b, y)
        return loss['teacher']+loss['student']+.1*loss['matching']+.001*loss['kl']
