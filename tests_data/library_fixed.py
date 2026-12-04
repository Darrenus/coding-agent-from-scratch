"""一个小图书馆模块：借书、还书、算逾期罚款。"""

LOAN_DAYS = 14
FINE_PER_DAY = 0.5
MAX_FINE = 10.0


class Library:
    def __init__(self):
        self.books = {}          # book_id -> {"title": str, "copies": int}
        self.loans = {}          # (book_id, member) -> 借出那天

    def add_book(self, book_id, title, copies=1):
        self.books[book_id] = {"title": title, "copies": copies}

    def available(self, book_id):
        out = sum(1 for (b, _m) in self.loans if b == book_id)
        return self.books[book_id]["copies"] - out

    def borrow(self, book_id, member, day):
        if self.available(book_id) <= 0:
            raise ValueError("没有可借的副本")
        self.loans[(book_id, member)] = day

    def give_back(self, book_id, member, day):
        """还书，返回罚款金额。"""
        start = self.loans.pop((book_id, member))
        late = day - start - LOAN_DAYS
        if late <= 0:
            return 0.0
        return min(late * FINE_PER_DAY, MAX_FINE)

    def borrowed_by(self, member):
        titles = [self.books[b]["title"] for (b, m) in self.loans if m == member]
        return sorted(titles)
