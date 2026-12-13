class Patch:
    SIZE = 64

    def __init__(self, patient_id, mask):
        self.patient_id = patient_id
        self.mask = mask

    def area(self):
        return sum(sum(row) for row in self.mask)

    def is_empty(self):
        return self.area() == 0

p = Patch("LIDC-IDRI-0001", [[0, 1], [1, 1]])
q = Patch("LIDC-IDRI-0002", [[0, 0], [0, 0]])
print(p.area(), p.is_empty(), q.is_empty())
print(Patch.area(p))
print(Patch.SIZE, p.SIZE, q.SIZE)
p.SIZE = 32
print(Patch.SIZE, p.SIZE, q.SIZE)

class Block:
    def __init__(self, name):
        self.name = name

    def forward(self, x):
        return x

    def __repr__(self):
        return f"{self.__class__.__name__}(name={self.name!r})"

class Scale(Block):
    def __init__(self, name, factor):
        super().__init__(name)
        Scale.check_factor(factor)
        self.factor = factor

    def forward(self, x):
        return x * self.factor

    @staticmethod
    def check_factor(f):
        if f <= 0:
            raise ValueError(f"factor phải > 0, nhận {f!r}")

    @classmethod
    def from_config(cls, cfg):
        return cls(cfg["name"], cfg["factor"])

class AddBias(Block):
    def __init__(self, name, bias):
        super().__init__(name)
        self.bias = bias

    def forward(self, x):
        return x + self.bias

blocks = [Block("id"), Scale("x2", 2), AddBias("+1", 1)]
for b in blocks:
    print(b, b.forward(5))
print(isinstance(blocks[1], Block), isinstance(blocks[1], AddBias))
s = Scale.from_config({"name": "x3", "factor": 3})
print(s, s.factor)
try:
    Scale("bad", 0)
except ValueError as e:
    print("Lỗi:", e)

class Pipeline:
    def __init__(self, blocks):
        self.blocks = blocks

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, i):
        return self.blocks[i]

    def __call__(self, x):
        for b in self.blocks:
            x = b.forward(x)
        return x

pipe = Pipeline([Scale("x2", 2), AddBias("+1", 1), Scale("x10", 10)])
print(len(pipe), pipe[1], pipe(3))

def make(name, factor=2):
    return f"{name}:{factor}"
kw = {"name": "x5", "factor": 5}
print(make(**kw))
kw2 = {"name": "a", "factor": 9}
kw2.pop("factor", None)
print(make(factor=7, **kw2))
